"""Deterministic 9-step trading orchestrator (runs locally or via GitHub Actions)."""

from __future__ import annotations

import argparse
import logging
import os
import time
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from typing import Any

from bot.config import BotConfig, get_code_version
from bot.dashboard import export_dashboard_data, resolve_true_starting_balance
from bot.execution import ExecutionEngine
from bot.forecaster import PROMPT_VERSION, Superforecaster
from bot.market_data import build_market_data_context
from bot.math_utils import maker_buy_price, to_decimal
from bot.news import build_news_query, fetch_market_news
from bot.overseer import Overseer, TradeProposal, choose_entry_execution
from bot.polysim_client import PolySimWrapper
from bot.scanner import MarketCandidate, MarketScanner, evaluate_market_context
from bot.state import StateStore, hash_text, utc_now_iso

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
log = logging.getLogger("orchestrator")


def _update_brier_scores(client: PolySimWrapper, state: StateStore) -> int:
    """Check settlements and unresolved forecast markets to update Brier scores."""
    total_updated = 0
    try:
        settlements = client.get_settlements(limit=100)
        for s in settlements:
            mid = str(s.get("market_id") or "")
            res = str(s.get("resolved_outcome") or s.get("winning_outcome") or "").lower()
            if mid and res in {"yes", "no"}:
                total_updated += state.update_resolved_market_brier(mid, res == "yes")
    except Exception as exc:
        log.debug("Settlement check skipped: %s", exc)

    for mid in state.list_unresolved_forecast_market_ids(limit=15):
        try:
            m = client.get_market(mid)
            res = str(m.get("resolved_outcome") or "").lower()
            if res in {"yes", "no"}:
                total_updated += state.update_resolved_market_brier(mid, res == "yes")
            else:
                state.mark_forecast_market_checked(mid)
        except Exception:
            state.mark_forecast_market_checked(mid)
            continue
    return total_updated


def _re_evaluate_positions(
    *,
    cfg: BotConfig,
    client: PolySimWrapper,
    state: StateStore,
    forecaster: Superforecaster,
    overseer: Overseer,
    execution: ExecutionEngine,
    positions: list[dict[str, Any]],
    market_categories: dict[str, str],
) -> tuple[int, int, int]:
    """Check open positions for breaking news, take-profit, or thesis-break exits."""
    llm_calls = 0
    attempted = 0
    executed = 0
    now = datetime.now(timezone.utc)

    for pos in positions:
        mid = str(pos.get("market_id") or pos.get("condition_id") or "")
        qty = to_decimal(pos.get("quantity") or pos.get("size"))
        if not mid or qty <= Decimal("0"):
            continue
        outcome = str(pos.get("outcome") or "Yes")
        question = str(pos.get("question") or "")
        avg_entry = to_decimal(pos.get("avg_entry_price") or pos.get("avg_price"))
        cat = market_categories.get(mid, str(pos.get("category") or "other")).lower()

        try:
            book = client.get_orderbook(mid, outcome=outcome, depth=10)
            met = client.parse_book_metrics(book)
        except Exception:
            met = None
        if not met:
            continue

        latest = state.get_latest_forecast(mid)
        need_reforecast = latest is None
        news_articles: list[dict[str, Any]] = []

        if question:
            q = build_news_query(question)
            raw_news = fetch_market_news(q, category=cat, max_age_hours=48, max_items=10)
            news_articles, new_cnt = state.annotate_news(mid, raw_news)
            if new_cnt > 0:
                need_reforecast = True
            elif latest is not None:
                last_dt = state.get_recent_forecast_time(mid)
                if last_dt and (now - last_dt) > timedelta(hours=12):
                    need_reforecast = True

        p_true_outcome: Decimal | None = None
        if need_reforecast and question and llm_calls < cfg.max_forecasts_per_run:
            try:
                mkt_yes_mid = met["mid"] if outcome.lower() == "yes" else (Decimal("1") - met["mid"])
                desc = ""
                end_date_iso = str(latest.get("end_date") or "") if latest else ""
                try:
                    detail = client.get_market(mid)
                    desc = str(detail.get("description") or detail.get("rules") or detail.get("event_title") or "")
                    if detail.get("end_date"):
                        end_date_iso = str(detail.get("end_date"))
                except Exception:
                    pass
                days_rem: float | None = None
                if end_date_iso:
                    try:
                        end_dt = datetime.fromisoformat(end_date_iso.replace("Z", "+00:00"))
                        if end_dt.tzinfo is None:
                            end_dt = end_dt.replace(tzinfo=timezone.utc)
                        rem = (end_dt.astimezone(timezone.utc) - now).total_seconds() / 86400.0
                        if rem > 0.0:
                            days_rem = rem
                    except ValueError:
                        days_rem = None
                try:
                    mkt_ctx = build_market_data_context(question, cat, days_remaining=days_rem)
                except Exception:
                    mkt_ctx = ""
                fc = forecaster.forecast(
                    question=question,
                    description=desc,
                    end_date_iso=end_date_iso,
                    market_price_yes=mkt_yes_mid,
                    news_articles=news_articles,
                    market_context=mkt_ctx,
                )
                llm_calls += fc.api_attempts
                state.mark_news_seen(mid, news_articles)
                p_true_outcome = fc.p_blended if outcome.lower() == "yes" else (Decimal("1") - fc.p_blended)
                edge_now = p_true_outcome - met["mid"]
                state.record_forecast(
                    {
                        "market_id": mid,
                        "question": question,
                        "category": cat,
                        "end_date": end_date_iso,
                        "market_price": f"{mkt_yes_mid:.4f}",
                        "p_blind": f"{fc.p_blind:.4f}",
                        "p_blended": f"{fc.p_blended:.4f}",
                        "confidence": f"{fc.confidence:.4f}",
                        "catalyst_freshness": fc.catalyst_freshness,
                        "edge_net": f"{edge_now:.4f}",
                        "strategy_type": "position_review",
                        "resolution_risk": fc.resolution_risk,
                        "reasoning": fc.raw_reasoning,
                    }
                )
            except Exception as exc:
                llm_calls += int(getattr(exc, "api_attempts", 0))
                log.warning("Position re-forecast failed for %s: %s", mid, exc)

        if p_true_outcome is None and latest is not None:
            p_yes = to_decimal(latest.get("p_blended"), "0.5")
            p_true_outcome = p_yes if outcome.lower() == "yes" else (Decimal("1") - p_yes)

        if p_true_outcome is None:
            continue

        token_id = str(book.get("token_id") or pos.get("token_id") or "")
        fee_bps = client.get_fee_rate_bps(token_id) if token_id else 500

        exit_prop = overseer.evaluate_position_exit(
            market_id=mid,
            question=question or mid,
            category=cat,
            outcome=outcome,
            shares_held=qty,
            avg_entry_price=avg_entry,
            best_bid=met["best_bid"],
            best_ask=met["best_ask"],
            tick_size=met["tick_size"],
            min_order_size=met["min_order_size"],
            p_true_outcome=p_true_outcome,
            fee_rate_bps=fee_bps,
        )
        if exit_prop:
            attempted += 1
            ok, msg = execution.execute_sell_exit(exit_prop, qty)
            log.info("Exit order %s: %s", mid, msg)
            if ok:
                executed += execution.last_executed_delta

    return llm_calls, attempted, executed


def _resolve_cycle_key(cycle_key: str | None) -> str:
    """Resolve a stable run identifier across retries (explicit > CYCLE_KEY > GITHUB_RUN_ID > UTC)."""
    if cycle_key and cycle_key.strip():
        return cycle_key.strip()
    env_ck = os.getenv("CYCLE_KEY", "").strip()
    if env_ck:
        return env_ck
    gha_run_id = os.getenv("GITHUB_RUN_ID", "").strip()
    if gha_run_id:
        return f"gha-{gha_run_id}"
    return utc_now_iso()


def _record_skip_decision(
    *,
    state: StateStore,
    cand: MarketCandidate,
    effective_cycle_key: str,
    scanner_rank: int | None,
    outcome_action: str,
    context_status: str | None = None,
    context_reason: str | None = None,
    eff_event_title: str | None = None,
    eff_rules: str | None = None,
) -> bool:
    """Persist an idempotent non-forecast candidate decision for full scanner coverage."""
    ev_title = cand.event_title if eff_event_title is None else eff_event_title
    rules = cand.description if eff_rules is None else eff_rules
    ctx_status = cand.context_status if context_status is None else context_status
    ctx_reason = cand.context_reason if context_reason is None else context_reason
    _, inserted = state.record_candidate_evaluation(
        {
            "dedup_key": hash_text(f"{effective_cycle_key}::{cand.condition_id}::eval"),
            "cycle_key": effective_cycle_key,
            "scanner_rank": scanner_rank,
            "ts": utc_now_iso(),
            "market_id": cand.condition_id,
            "event_group_id": cand.event_group_id,
            "question": cand.question,
            "event_title": ev_title,
            "rules": rules,
            "market_price": f"{cand.mid:.4f}",
            "market_price_observed_at": cand.market_price_observed_at or utc_now_iso(),
            "context_status": ctx_status,
            "context_reason": ctx_reason,
            "outcome_action": outcome_action,
        }
    )
    return inserted


def _persist_forecast_snapshot(
    *,
    state: StateStore,
    cand: MarketCandidate,
    fc: Any,
    edge_net: Decimal,
    strategy_type: str,
    eff_event_title: str,
    eff_rules: str,
    mkt_ctx: str,
    arts: list[dict[str, Any]],
    cfg: BotConfig,
    code_version: str,
    config_version: str,
    effective_cycle_key: str,
    scanner_rank: int | None = None,
    after_immutable_hook: Any | None = None,
) -> tuple[int, bool]:
    """Atomically write immutable forecast_records, legacy forecasts, and linked candidate_evaluations."""
    end_date_iso = cand.end_date.isoformat() if cand.end_date else ""
    observed_at = cand.market_price_observed_at or utc_now_iso()
    ts_now = utc_now_iso()

    context_used = {
        "event_title": eff_event_title,
        "rules": eff_rules,
        "market_data_context": mkt_ctx,
        "prompt_text": str(getattr(fc, "prompt_text", "") or ""),
        "news_articles": [
            {
                "title": str(a.get("title") or ""),
                "source": str(a.get("source") or ""),
                "snippet": str(a.get("snippet") or ""),
                "age_hours": a.get("age_hours"),
                "is_new": bool(a.get("is_new")),
                "published_at": str(a.get("published_at") or ""),
                "link": str(a.get("link") or ""),
            }
            for a in arts[:6]
        ],
        "end_date": end_date_iso,
    }
    model_used = str(getattr(fc, "model_used", "") or cfg.gemini_model)
    immutable_data = {
        "dedup_key": hash_text(f"{effective_cycle_key}::{cand.condition_id}::forecast"),
        "ts": ts_now,
        "market_id": cand.condition_id,
        "event_group_id": cand.event_group_id,
        "question": cand.question,
        "category": cand.category,
        "end_date": end_date_iso,
        "market_price": f"{cand.mid:.4f}",
        "market_price_observed_at": observed_at,
        "context_status": "complete",
        "context_reason": "",
        "context_used": context_used,
        "model_version": model_used,
        "prompt_version": PROMPT_VERSION,
        "code_version": code_version,
        "config_version": config_version,
        "p_blind": f"{fc.p_blind:.4f}",
        "p_blended": f"{fc.p_blended:.4f}",
        "confidence": f"{fc.confidence:.4f}",
        "catalyst_freshness": fc.catalyst_freshness,
        "edge_net": f"{edge_net:.4f}",
        "strategy_type": strategy_type,
        "resolution_risk": fc.resolution_risk,
        "reasoning": fc.raw_reasoning,
        "forecast_only": cfg.forecast_only,
    }
    legacy_data = {
        "ts": ts_now,
        "market_id": cand.condition_id,
        "question": cand.question,
        "category": cand.category,
        "end_date": end_date_iso,
        "market_price": f"{cand.mid:.4f}",
        "p_blind": f"{fc.p_blind:.4f}",
        "p_blended": f"{fc.p_blended:.4f}",
        "confidence": f"{fc.confidence:.4f}",
        "catalyst_freshness": fc.catalyst_freshness,
        "edge_net": f"{edge_net:.4f}",
        "strategy_type": strategy_type,
        "resolution_risk": fc.resolution_risk,
        "reasoning": fc.raw_reasoning,
    }
    evaluation_data = {
        "dedup_key": hash_text(f"{effective_cycle_key}::{cand.condition_id}::eval"),
        "cycle_key": effective_cycle_key,
        "scanner_rank": scanner_rank,
        "ts": ts_now,
        "market_id": cand.condition_id,
        "event_group_id": cand.event_group_id,
        "question": cand.question,
        "event_title": eff_event_title,
        "rules": eff_rules,
        "market_price": f"{cand.mid:.4f}",
        "market_price_observed_at": observed_at,
        "context_status": "complete",
        "context_reason": "",
        "outcome_action": "forecasted",
    }
    return state.record_forecast_bundle(
        immutable_data=immutable_data,
        legacy_data=legacy_data,
        evaluation_data=evaluation_data,
        after_immutable_hook=after_immutable_hook,
    )


def run_cycle(
    dry_run_override: bool | None = None,
    forecast_only_override: bool | None = None,
    cycle_key: str | None = None,
) -> int:
    t0 = time.monotonic()
    cfg = BotConfig.from_env(
        dry_run_override=dry_run_override,
        forecast_only_override=forecast_only_override,
    )
    errors: list[str] = []

    if not cfg.polysim_api_key or not cfg.gemini_api_key:
        log.error("POLYSIM_API_KEY and GEMINI_API_KEY must be set in .env or environment.")
        return 1

    effective_cycle_key = _resolve_cycle_key(cycle_key)
    code_version = get_code_version()
    config_version = cfg.config_version_hash()

    log.info(
        "Starting cycle (DRY_RUN=%s, FORECAST_ONLY=%s, cycle_key=%s, model=%s)",
        cfg.dry_run,
        cfg.forecast_only,
        effective_cycle_key,
        cfg.gemini_model,
    )

    with PolySimWrapper(cfg) as client, StateStore(cfg.db_path) as state:
        overseer = Overseer(cfg)
        forecaster = Superforecaster(cfg)
        execution = ExecutionEngine(client, state, cfg)
        scanner = MarketScanner(client, cfg)

        # 1. Sync account state & update Brier scores
        balance = client.get_balance()
        portfolio = client.get_portfolio()
        positions = client.get_positions(status="OPEN")
        open_orders = client.get_open_orders()
        brier_updates = _update_brier_scores(client, state)

        cash_usd = to_decimal(balance.get("balance"))
        equity_usd = to_decimal(balance.get("total_value"), str(cash_usd))
        unrealized_pnl = sum((to_decimal(p.get("unrealized_pnl")) for p in positions), Decimal("0"))
        starting_bal = resolve_true_starting_balance(client, state, balance)
        realized_pnl = equity_usd - starting_bal - unrealized_pnl

        dd_24h = state.get_24h_drawdown(equity_usd)
        circuit_breaker = dd_24h <= cfg.circuit_breaker_24h_dd
        if circuit_breaker:
            log.warning("CIRCUIT BREAKER ACTIVE: 24h drawdown %s <= %s", dd_24h, cfg.circuit_breaker_24h_dd)

        # 2. Cancel stale resting orders (disabled in forecast_only mode)
        stale_cancelled = 0
        if not cfg.forecast_only:
            for stale_ord in overseer.find_stale_orders(open_orders):
                if execution.cancel_stale_order(stale_ord):
                    stale_cancelled += 1
            if stale_cancelled > 0:
                try:
                    open_orders = client.get_open_orders()
                except Exception as exc:
                    log.warning("Failed to refresh open orders after cancel: %s", exc)

        synced_executed = sum(execution.apply_order_confirmation(ord_row) for ord_row in open_orders)
        fill_sync = {
            "new_executions": 0,
            "duplicate_skipped": 0,
            "attributions_repaired": 0,
            "journal_updates": 0,
            "fully_executed_delta": 0,
        }
        try:
            fill_sync = execution.sync_api_fills(count_since_utc="2026-12-01T00:00:00+00:00")
            synced_executed += int(fill_sync.get("fully_executed_delta", 0))
        except Exception as exc:
            log.warning("API fill sync skipped: %s", exc)

        # 3. Scan markets for Alpha A/B/C
        candidates, market_categories, total_scanned = scanner.scan()
        log.info("Scanned %d markets -> %d filtered candidates", total_scanned, len(candidates))

        total_exp, by_market, by_category = overseer.compute_portfolio_exposure(
            positions, open_orders, market_categories
        )
        by_event_group: dict[str, Decimal] = {}
        cand_eg_by_mid = {c.condition_id: c.event_group_id for c in candidates if c.event_group_id}
        for mid_exp, val_exp in by_market.items():
            eg_id = cand_eg_by_mid.get(mid_exp)
            if eg_id:
                by_event_group[eg_id] = by_event_group.get(eg_id, Decimal("0")) + val_exp

        deployed_pct = (total_exp / equity_usd * Decimal("100")) if equity_usd > 0 else Decimal("0")
        synced_total_exp = total_exp
        synced_cash_usd = cash_usd

        # 4. Re-evaluate open positions (disabled in forecast_only mode)
        if cfg.forecast_only:
            pos_llm, pos_att, pos_exec = 0, 0, 0
        else:
            pos_llm, pos_att, pos_exec = _re_evaluate_positions(
                cfg=cfg,
                client=client,
                state=state,
                forecaster=forecaster,
                overseer=overseer,
                execution=execution,
                positions=positions,
                market_categories=market_categories,
            )

        llm_calls = pos_llm
        trades_attempted = pos_att
        trades_executed = pos_exec + synced_executed
        meaningful_eval_logged = 0
        immutable_forecasts_logged = 0

        open_order_markets = {
            str(o.get("market_id") or o.get("market") or "") for o in open_orders
        }

        # Deduplicate scanner candidates by condition_id and assign 1-based scanner rank
        unique_candidates: list[MarketCandidate] = []
        seen_candidate_ids: set[str] = set()
        for cand in candidates:
            if not cand.condition_id or cand.condition_id in seen_candidate_ids:
                continue
            seen_candidate_ids.add(cand.condition_id)
            unique_candidates.append(cand)
        rank_by_mid = {c.condition_id: idx for idx, c in enumerate(unique_candidates, start=1)}

        # Record coverage decision for every candidate beyond top 25
        for cand in unique_candidates[25:]:
            _record_skip_decision(
                state=state,
                cand=cand,
                effective_cycle_key=effective_cycle_key,
                scanner_rank=rank_by_mid.get(cand.condition_id),
                outcome_action="skipped_rank_cutoff",
                context_reason=cand.context_reason or "rank_above_25",
            )

        # 5. Enforce unified context gate, filter capped/cooldown markets, and annotate news read-only
        now = datetime.now(timezone.utc)
        single_cap_95 = equity_usd * cfg.max_single_market_pct * Decimal("0.95")
        eligible_candidates: list[MarketCandidate] = []
        enriched_news: dict[str, tuple[list[dict[str, Any]], int]] = {}
        for cand in unique_candidates[:25]:
            cand_rank = rank_by_mid.get(cand.condition_id)
            fc_dedup_key = hash_text(f"{effective_cycle_key}::{cand.condition_id}::forecast")
            eval_dedup_key = hash_text(f"{effective_cycle_key}::{cand.condition_id}::eval")
            if state.has_immutable_forecast(fc_dedup_key):
                if state.ensure_forecast_bundle_links(
                    fc_dedup_key=fc_dedup_key,
                    eval_dedup_key=eval_dedup_key,
                    cycle_key=effective_cycle_key,
                    scanner_rank=cand_rank,
                    event_title=cand.event_title,
                    rules=cand.description,
                ):
                    meaningful_eval_logged += 1
                continue
            if state.has_candidate_evaluation(eval_dedup_key):
                continue

            if cand.context_status != "complete":
                if _record_skip_decision(
                    state=state,
                    cand=cand,
                    effective_cycle_key=effective_cycle_key,
                    scanner_rank=cand_rank,
                    outcome_action="skipped_context_incomplete",
                ):
                    meaningful_eval_logged += 1
                log.info(
                    "Context gate skipped %s (%s): %s",
                    cand.condition_id,
                    cand.context_status,
                    cand.context_reason,
                )
                continue

            if not cfg.forecast_only:
                if cand.condition_id in open_order_markets:
                    _record_skip_decision(
                        state=state,
                        cand=cand,
                        effective_cycle_key=effective_cycle_key,
                        scanner_rank=cand_rank,
                        outcome_action="skipped_open_order",
                    )
                    continue
                if by_market.get(cand.condition_id, Decimal("0")) >= single_cap_95:
                    _record_skip_decision(
                        state=state,
                        cand=cand,
                        effective_cycle_key=effective_cycle_key,
                        scanner_rank=cand_rank,
                        outcome_action="skipped_market_cap",
                    )
                    continue
                if cand.event_group_id and by_event_group.get(cand.event_group_id, Decimal("0")) >= single_cap_95:
                    _record_skip_decision(
                        state=state,
                        cand=cand,
                        effective_cycle_key=effective_cycle_key,
                        scanner_rank=cand_rank,
                        outcome_action="skipped_event_group_cap",
                    )
                    continue

            latest_fc = state.get_latest_forecast(cand.condition_id)
            if latest_fc is not None:
                is_rejected = (
                    str(latest_fc.get("strategy_type") or "") == "carry_rejected"
                    or str(latest_fc.get("resolution_risk") or "") == "high"
                )
                if is_rejected:
                    try:
                        rej_dt = datetime.fromisoformat(str(latest_fc["ts"]).replace("Z", "+00:00"))
                        if rej_dt.tzinfo is None:
                            rej_dt = rej_dt.replace(tzinfo=timezone.utc)
                        if (now - rej_dt) < timedelta(hours=12):
                            _record_skip_decision(
                                state=state,
                                cand=cand,
                                effective_cycle_key=effective_cycle_key,
                                scanner_rank=cand_rank,
                                outcome_action="skipped_rejected_cooldown",
                            )
                            continue
                    except ValueError:
                        pass

            eligible_candidates.append(cand)
            if cand.strategy_type == "structural_arb":
                enriched_news[cand.condition_id] = ([], 0)
                continue
            q_str = build_news_query(cand.question, cand.event_title)
            raw_arts = fetch_market_news(q_str, category=cand.category, max_age_hours=48, max_items=10)
            arts, _ = state.annotate_news(cand.condition_id, raw_arts)
            top_arts = arts[:6]
            new_cnt = sum(1 for a in top_arts if a.get("is_new"))
            enriched_news[cand.condition_id] = (top_arts, new_cnt)

        # Prioritize: structural_arb > candidates with new unseen news > high-score carry/news_lag
        def _priority_key(c: MarketCandidate) -> tuple[int, int, float]:
            _, n_new = enriched_news.get(c.condition_id, ([], 0))
            is_struct = 1 if c.strategy_type == "structural_arb" else 0
            return (is_struct, 1 if n_new > 0 else 0, c.score)

        ranked = sorted(eligible_candidates, key=_priority_key, reverse=True)

        # 6. Forecast & evaluate trades
        new_buys_executed = 0
        for cand in ranked:
            cand_rank = rank_by_mid.get(cand.condition_id)
            if not cfg.forecast_only and new_buys_executed >= cfg.max_new_buys_per_run:
                _record_skip_decision(
                    state=state,
                    cand=cand,
                    effective_cycle_key=effective_cycle_key,
                    scanner_rank=cand_rank,
                    outcome_action="skipped_buy_pace_cap",
                )
                continue
            if not cfg.forecast_only and cand.condition_id in open_order_markets:
                _record_skip_decision(
                    state=state,
                    cand=cand,
                    effective_cycle_key=effective_cycle_key,
                    scanner_rank=cand_rank,
                    outcome_action="skipped_open_order",
                )
                continue

            arts, new_cnt = enriched_news.get(cand.condition_id, ([], 0))
            last_fc_dt = state.get_recent_forecast_time(cand.condition_id)
            recently_forecasted = last_fc_dt is not None and (now - last_fc_dt) < timedelta(hours=6)

            proposal: TradeProposal | None = None

            if cand.strategy_type == "structural_arb":
                if cfg.forecast_only:
                    _record_skip_decision(
                        state=state,
                        cand=cand,
                        effective_cycle_key=effective_cycle_key,
                        scanner_rank=cand_rank,
                        outcome_action="skipped_structural_forecast_only",
                    )
                    continue
                _record_skip_decision(
                    state=state,
                    cand=cand,
                    effective_cycle_key=effective_cycle_key,
                    scanner_rank=cand_rank,
                    outcome_action="evaluated_structural_arb",
                )
                # Pure mathematical anomaly -> construct maker buy without LLM tokens
                entry_price = maker_buy_price(cand.best_bid, cand.best_ask, cand.tick_size)
                # Conservative implied fair probability for structural monotonicity/bundle edge
                p_true = min(Decimal("0.98"), entry_price + Decimal("0.04"))
                edge_net = p_true - entry_price
                proposal = TradeProposal(
                    market_id=cand.condition_id,
                    question=cand.question,
                    category=cand.category,
                    outcome="Yes",
                    side="BUY",
                    order_mode="maker_limit",
                    limit_price=entry_price,
                    tick_size=cand.tick_size,
                    min_order_size=cand.min_order_size,
                    p_true_outcome=p_true,
                    edge_net=edge_net,
                    strategy_type="structural_arb",
                    rationale=cand.structural_note,
                    est_fee_bps=0,
                )
            else:
                fc_dedup_key = hash_text(f"{effective_cycle_key}::{cand.condition_id}::forecast")
                eval_dedup_key = hash_text(f"{effective_cycle_key}::{cand.condition_id}::eval")
                if state.has_immutable_forecast(fc_dedup_key):
                    if state.ensure_forecast_bundle_links(
                        fc_dedup_key=fc_dedup_key,
                        eval_dedup_key=eval_dedup_key,
                        cycle_key=effective_cycle_key,
                        scanner_rank=cand_rank,
                        event_title=cand.event_title,
                        rules=cand.description,
                    ):
                        meaningful_eval_logged += 1
                    log.info(
                        "Skipping duplicate forecast within same cycle_key=%s for %s",
                        effective_cycle_key,
                        cand.condition_id,
                    )
                    continue
                if llm_calls >= cfg.max_forecasts_per_run:
                    if _record_skip_decision(
                        state=state,
                        cand=cand,
                        effective_cycle_key=effective_cycle_key,
                        scanner_rank=cand_rank,
                        outcome_action="skipped_budget",
                    ):
                        meaningful_eval_logged += 1
                    continue
                if recently_forecasted and new_cnt == 0:
                    _record_skip_decision(
                        state=state,
                        cand=cand,
                        effective_cycle_key=effective_cycle_key,
                        scanner_rank=cand_rank,
                        outcome_action="skipped_cooldown",
                    )
                    continue

                # Enrich full event title & rules (PolySim detail -> SQLite cache -> Polymarket Gamma API)
                eff_event_title = cand.event_title
                eff_rules = cand.description
                try:
                    detail = client.get_market(cand.condition_id)
                    if isinstance(detail, dict):
                        eff_event_title = str(detail.get("event_title") or eff_event_title or "").strip()
                        eff_rules = str(detail.get("description") or detail.get("rules") or eff_rules or "").strip()
                except Exception:
                    pass
                if not eff_rules:
                    cached_rules = state.get_cached_market_rules(cand.condition_id)
                    if cached_rules is not None:
                        eff_rules = cached_rules
                    elif hasattr(client, "get_market_rules"):
                        try:
                            fetched_rules = str(
                                client.get_market_rules(cand.condition_id, slug=cand.slug) or ""
                            ).strip()
                            state.set_cached_market_rules(cand.condition_id, fetched_rules)
                            eff_rules = fetched_rules
                        except Exception:
                            pass

                ctx_status, ctx_reason = evaluate_market_context(
                    cand.question,
                    eff_event_title,
                    eff_rules,
                    cand.end_date,
                )
                if ctx_status != "complete":
                    if _record_skip_decision(
                        state=state,
                        cand=cand,
                        effective_cycle_key=effective_cycle_key,
                        scanner_rank=cand_rank,
                        outcome_action="skipped_context_incomplete",
                        context_status=ctx_status,
                        context_reason=ctx_reason,
                        eff_event_title=eff_event_title,
                        eff_rules=eff_rules,
                    ):
                        meaningful_eval_logged += 1
                    continue

                combined_parts: list[str] = []
                if eff_event_title:
                    combined_parts.append(f"Event: {eff_event_title}")
                if eff_rules and eff_rules != eff_event_title:
                    combined_parts.append(f"Rules: {eff_rules}")
                desc = "\n".join(combined_parts)

                try:
                    try:
                        mkt_ctx = build_market_data_context(
                            cand.question,
                            cand.category,
                            days_remaining=cand.days_to_resolution,
                        )
                    except Exception:
                        mkt_ctx = ""
                    fc = forecaster.forecast(
                        question=cand.question,
                        description=desc,
                        end_date_iso=cand.end_date.isoformat() if cand.end_date else "",
                        market_price_yes=cand.mid,
                        news_articles=arts,
                        market_context=mkt_ctx,
                    )
                    llm_calls += fc.api_attempts
                    state.mark_news_seen(cand.condition_id, arts)
                except Exception as exc:
                    llm_calls += int(getattr(exc, "api_attempts", 0))
                    err = f"Forecaster error for {cand.condition_id}: {exc}"
                    log.warning(err)
                    errors.append(err)
                    if _record_skip_decision(
                        state=state,
                        cand=cand,
                        effective_cycle_key=effective_cycle_key,
                        scanner_rank=cand_rank,
                        outcome_action="skipped_model_error",
                        context_status=ctx_status,
                        context_reason=str(exc)[:300],
                        eff_event_title=eff_event_title,
                        eff_rules=eff_rules,
                    ):
                        meaningful_eval_logged += 1
                    continue

                if fc.resolution_risk == "high":
                    _, inserted_fc = _persist_forecast_snapshot(
                        state=state,
                        cand=cand,
                        fc=fc,
                        edge_net=Decimal("0"),
                        strategy_type=cand.strategy_type,
                        eff_event_title=eff_event_title,
                        eff_rules=eff_rules,
                        mkt_ctx=mkt_ctx,
                        arts=arts,
                        cfg=cfg,
                        code_version=code_version,
                        config_version=config_version,
                        effective_cycle_key=effective_cycle_key,
                        scanner_rank=cand_rank,
                    )
                    if inserted_fc:
                        immutable_forecasts_logged += 1
                    log.info("Skipped %s due to high resolution_trap_risk", cand.question[:50])
                    continue

                # Determine optimal side (Yes vs No) & exact order book for that side
                yes_entry = maker_buy_price(cand.best_bid, cand.best_ask, cand.tick_size)
                yes_edge = fc.p_blended - yes_entry

                no_bid_est = Decimal("1") - cand.best_ask
                no_ask_est = Decimal("1") - cand.best_bid
                no_entry_est = maker_buy_price(no_bid_est, no_ask_est, cand.tick_size)
                no_edge_est = (Decimal("1") - fc.p_blended) - no_entry_est

                chosen_outcome = "Yes"
                entry_price = yes_entry
                chosen_ask = cand.best_ask
                chosen_token_id = cand.yes_token_id
                p_true_outcome = fc.p_blended
                edge_net = yes_edge
                tick_sz = cand.tick_size
                min_sz = cand.min_order_size

                if no_edge_est > yes_edge and no_edge_est > Decimal("0"):
                    # Fetch exact NO order book to verify real tick size, spread, and min_order_size
                    try:
                        no_book = client.get_orderbook(cand.condition_id, outcome="No", depth=10)
                        no_met = client.parse_book_metrics(no_book)
                    except Exception:
                        no_met = None
                    if no_met:
                        chosen_outcome = "No"
                        tick_sz = no_met["tick_size"]
                        min_sz = no_met["min_order_size"]
                        entry_price = maker_buy_price(no_met["best_bid"], no_met["best_ask"], tick_sz)
                        chosen_ask = no_met["best_ask"]
                        chosen_token_id = cand.no_token_id
                        p_true_outcome = Decimal("1") - fc.p_blended
                        edge_net = p_true_outcome - entry_price

                # Carry candidates are strictly for high-probability bonds; do not flip them into longshot bets
                effective_strategy = cand.strategy_type
                if cand.strategy_type == "carry" and chosen_outcome != cand.suggested_outcome:
                    _, inserted_fc = _persist_forecast_snapshot(
                        state=state,
                        cand=cand,
                        fc=fc,
                        edge_net=Decimal("0"),
                        strategy_type="carry_rejected",
                        eff_event_title=eff_event_title,
                        eff_rules=eff_rules,
                        mkt_ctx=mkt_ctx,
                        arts=arts,
                        cfg=cfg,
                        code_version=code_version,
                        config_version=config_version,
                        effective_cycle_key=effective_cycle_key,
                        scanner_rank=cand_rank,
                    )
                    if inserted_fc:
                        immutable_forecasts_logged += 1
                    log.info("Overseer %s -> SKIP: Carry candidate disagreed with market consensus.", cand.question[:45])
                    continue

                # Default to 0% maker_limit; switch to marketable_limit (FAK taker) on high-edge breaking news
                fee_bps = 0
                if effective_strategy == "news_lag" and fc.catalyst_freshness == "breaking_lt_6h":
                    fee_bps = client.get_fee_rate_bps(chosen_token_id) if chosen_token_id else 500
                order_mode, entry_price, edge_net, est_fee_bps = choose_entry_execution(
                    strategy_type=effective_strategy,
                    catalyst_freshness=fc.catalyst_freshness,
                    p_true_outcome=p_true_outcome,
                    maker_price=entry_price,
                    best_ask=chosen_ask,
                    fee_rate_bps=fee_bps,
                    breaking_taker_min_edge_net=cfg.breaking_taker_min_edge_net,
                )
                if order_mode == "marketable_limit":
                    log.info(
                        "Hybrid-taker triggered for %s (%s): ask=%s fee_bps=%d edge_net=%.4f",
                        cand.question[:45],
                        chosen_outcome,
                        entry_price,
                        est_fee_bps,
                        edge_net,
                    )

                _, inserted_fc = _persist_forecast_snapshot(
                    state=state,
                    cand=cand,
                    fc=fc,
                    edge_net=edge_net,
                    strategy_type=effective_strategy,
                    eff_event_title=eff_event_title,
                    eff_rules=eff_rules,
                    mkt_ctx=mkt_ctx,
                    arts=arts,
                    cfg=cfg,
                    code_version=code_version,
                    config_version=config_version,
                    effective_cycle_key=effective_cycle_key,
                    scanner_rank=cand_rank,
                )
                if inserted_fc:
                    immutable_forecasts_logged += 1

                if cfg.forecast_only:
                    continue

                proposal = TradeProposal(
                    market_id=cand.condition_id,
                    question=cand.question,
                    category=cand.category,
                    outcome=chosen_outcome,
                    side="BUY",
                    order_mode=order_mode,
                    limit_price=entry_price,
                    tick_size=tick_sz,
                    min_order_size=min_sz,
                    p_true_outcome=p_true_outcome,
                    edge_net=edge_net,
                    strategy_type=effective_strategy,
                    rationale=f"[{effective_strategy}] {fc.summary_de}",
                    est_fee_bps=est_fee_bps,
                )

            if cfg.forecast_only or proposal is None:
                continue

            # 7. Overseer risk check & Quarter-Kelly sizing
            decision = overseer.evaluate_buy(
                proposal,
                equity_usd=equity_usd,
                cash_usd=cash_usd,
                total_exposure_usd=total_exp,
                market_exposure_usd=by_market.get(cand.condition_id, Decimal("0")),
                category_exposure_usd=by_category.get(cand.category, Decimal("0")),
                has_open_order_on_market=(cand.condition_id in open_order_markets),
                circuit_breaker_active=circuit_breaker,
                event_group_exposure_usd=by_event_group.get(cand.event_group_id, Decimal("0")),
            )
            if not decision.approved or decision.order is None:
                log.info("Overseer %s -> %s", cand.question[:45], decision.reason)
                continue

            # 8. Execute order
            trades_attempted += 1
            ok, msg = execution.execute_buy(decision.order, tick_size=proposal.tick_size)
            log.info("Execution %s -> %s", cand.question[:45], msg)
            if ok:
                trades_executed += execution.last_executed_delta
                new_buys_executed += 1
                notional = decision.order.notional_usd
                cash_usd -= notional
                total_exp += notional
                by_market[cand.condition_id] = by_market.get(cand.condition_id, Decimal("0")) + notional
                by_category[cand.category] = by_category.get(cand.category, Decimal("0")) + notional
                if cand.event_group_id:
                    by_event_group[cand.event_group_id] = by_event_group.get(cand.event_group_id, Decimal("0")) + notional
                open_order_markets.add(cand.condition_id)

        # 9. Export dashboard JSON & record run log (skip rewriting on idle 5-min checks)
        duration = round(time.monotonic() - t0, 2)
        last_snap = state.get_latest_equity_snapshot()
        now_snap = datetime.now(timezone.utc)
        snap_stale = True
        equity_changed = True
        if last_snap is not None:
            stale_window = timedelta(minutes=30) if cfg.forecast_only else timedelta(minutes=12)
            try:
                last_dt = datetime.fromisoformat(str(last_snap["ts"]).replace("Z", "+00:00"))
                if last_dt.tzinfo is None:
                    last_dt = last_dt.replace(tzinfo=timezone.utc)
                snap_stale = (now_snap - last_dt) >= stale_window
            except ValueError:
                snap_stale = True
            last_eq = to_decimal(last_snap.get("equity_usd"))
            cur_eq = equity_usd.quantize(Decimal("0.01"))
            last_pos = int(last_snap.get("open_positions_count") or 0)
            if cfg.forecast_only:
                equity_changed = (abs(last_eq - cur_eq) >= Decimal("25.00")) or (last_pos != len(positions))
            else:
                equity_changed = (last_eq != cur_eq) or (last_pos != len(positions))

        should_persist = (
            llm_calls > 0
            or trades_attempted > 0
            or brier_updates > 0
            or meaningful_eval_logged > 0
            or immutable_forecasts_logged > 0
            or fill_sync["new_executions"] > 0
            or fill_sync["attributions_repaired"] > 0
            or fill_sync["journal_updates"] > 0
            or len(errors) > 0
            or equity_changed
            or snap_stale
        )

        if should_persist:
            state.record_equity_snapshot(
                {
                    "cash_usd": f"{synced_cash_usd:.2f}",
                    "positions_value_usd": f"{synced_total_exp:.2f}",
                    "equity_usd": f"{equity_usd:.2f}",
                    "deployed_pct": f"{deployed_pct:.2f}",
                    "unrealized_pnl_usd": f"{unrealized_pnl:.2f}",
                    "realized_pnl_usd": f"{realized_pnl:.2f}",
                    "open_positions_count": len(positions),
                    "circuit_breaker_active": circuit_breaker,
                }
            )
            state.record_run(
                {
                    "dry_run": cfg.dry_run,
                    "markets_scanned": total_scanned,
                    "candidates_found": len(candidates),
                    "llm_calls": llm_calls,
                    "trades_attempted": trades_attempted,
                    "trades_executed": trades_executed,
                    "errors": errors,
                    "duration_sec": duration,
                }
            )
            export_dashboard_data(
                config=cfg,
                client=client,
                state=state,
                balance=balance,
                portfolio=portfolio,
                positions=positions,
                market_categories=market_categories,
                circuit_breaker_active=circuit_breaker,
            )
        else:
            log.info("Idle 5-min check (no new signals/changes); skipping commit-triggering dashboard rewrite.")
        log.info(
            "Cycle finished in %.2fs | scanned=%d candidates=%d llm=%d attempted=%d executed=%d",
            duration,
            total_scanned,
            len(candidates),
            llm_calls,
            trades_attempted,
            trades_executed,
        )
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="PolySimulator quantitative trading bot orchestrator.")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--dry-run", action="store_true", help="Force DRY_RUN=true (no live orders sent).")
    group.add_argument("--live", action="store_true", help="Force DRY_RUN=false (submit simulation orders).")
    parser.add_argument(
        "--forecast-only",
        action="store_true",
        help="Run prospective forecasts and read-only sync without cancelling, exiting, or placing orders.",
    )
    parser.add_argument(
        "--cycle-key",
        default=None,
        help="Optional stable run identifier for idempotent deduplication across retries.",
    )
    args = parser.parse_args(argv)

    override: bool | None = None
    if args.dry_run:
        override = True
    elif args.live:
        override = False

    return run_cycle(
        dry_run_override=override,
        forecast_only_override=True if args.forecast_only else None,
        cycle_key=args.cycle_key,
    )


if __name__ == "__main__":
    raise SystemExit(main())
