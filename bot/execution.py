"""Order execution module: constructs post-only maker orders first and logs every attempt."""

from __future__ import annotations

import logging
import uuid
from datetime import datetime, timezone
from decimal import Decimal
from typing import Any

from polysim_sdk import ApiError, PolySimError

from bot.config import BotConfig
from bot.math_utils import calc_taker_fee, first_present, maker_buy_price, maker_sell_price, to_decimal
from bot.overseer import ApprovedOrder, TradeProposal
from bot.polysim_client import PolySimWrapper
from bot.state import StateStore

log = logging.getLogger(__name__)


def _reported_fill(response: dict[str, Any], requested: Decimal) -> str | None:
    """Keep an explicit cumulative fill separate from the requested quantity."""
    value = to_decimal(first_present(response, "filled_quantity", "size_matched"), "-1")
    return str(value) if Decimal("0") <= value <= requested else None


def build_client_order_id(market_id: str, side: str, outcome: str) -> str:
    now = datetime.now(timezone.utc)
    stamp = now.strftime("%Y%m%d-%H%M%S")
    short_mkt = market_id.replace("0x", "")[:10]
    suffix = uuid.uuid4().hex[:6]
    return f"psb-{stamp}-{short_mkt}-{side.lower()}-{outcome.lower()[:1]}-{suffix}"


class ExecutionEngine:
    """Executes Overseer-approved orders against PolySimulator or records dry-run intents."""

    def __init__(self, client: PolySimWrapper, state: StateStore, config: BotConfig) -> None:
        self.client = client
        self.state = state
        self.cfg = config
        self.last_executed_delta: int = 0

    @staticmethod
    def price_for_entry(
        *,
        best_bid: Decimal,
        best_ask: Decimal,
        tick_size: Decimal,
        side: str,
        order_mode: str,
    ) -> Decimal:
        if order_mode == "maker_limit":
            if side.upper() == "BUY":
                return maker_buy_price(best_bid, best_ask, tick_size)
            return maker_sell_price(best_bid, best_ask, tick_size)
        return best_bid if side.upper() == "SELL" else best_ask

    def execute_buy(self, order: ApprovedOrder, *, tick_size: Decimal) -> tuple[bool, str]:
        self.last_executed_delta = 0
        coid = build_client_order_id(order.market_id, "BUY", order.outcome)
        est_fee = calc_taker_fee(order.quantity, order.price, order.est_fee_bps)

        if self.cfg.dry_run:
            self.last_executed_delta = self.state.record_trade(
                {
                    "client_order_id": coid,
                    "order_id": "DRY_RUN",
                    "market_id": order.market_id,
                    "question": order.question,
                    "outcome": order.outcome,
                    "side": "BUY",
                    "order_mode": order.order_mode,
                    "price": f"{order.price}",
                    "quantity": f"{order.quantity}",
                    "notional_usd": f"{order.notional_usd}",
                    "est_fee_usd": f"{est_fee}",
                    "edge_net": f"{order.edge_net:.4f}",
                    "strategy_type": order.strategy_type,
                    "status": "DRY_RUN",
                    "dry_run": True,
                    "rationale": order.rationale,
                }
            )
            return True, f"DRY_RUN BUY {order.quantity} {order.outcome} @ {order.price}"

        try:
            if order.order_mode == "maker_limit":
                resp = self.client.place_maker_limit_order(
                    market_id=order.market_id,
                    side="BUY",
                    outcome=order.outcome,
                    price=order.price,
                    quantity=order.quantity,
                    tick_size=tick_size,
                    client_order_id=coid,
                )
            else:
                resp = self.client.place_marketable_limit_order(
                    market_id=order.market_id,
                    side="BUY",
                    outcome=order.outcome,
                    limit_price=order.price,
                    quantity=order.quantity,
                    tick_size=tick_size,
                    client_order_id=coid,
                )
            status = str(resp.get("status") or "SUBMITTED")
            oid = str(resp.get("order_id") or resp.get("id") or "")
            reported_fee = first_present(resp, "fee")
            self.last_executed_delta = self.state.record_trade(
                {
                    "client_order_id": coid,
                    "order_id": oid,
                    "market_id": order.market_id,
                    "question": order.question,
                    "outcome": order.outcome,
                    "side": "BUY",
                    "order_mode": order.order_mode,
                    "price": f"{order.price}",
                    "quantity": f"{order.quantity}",
                    "notional_usd": f"{order.notional_usd}",
                    "est_fee_usd": str(est_fee if reported_fee is None else reported_fee),
                    "filled_quantity": _reported_fill(resp, order.quantity),
                    "edge_net": f"{order.edge_net:.4f}",
                    "strategy_type": order.strategy_type,
                    "status": status,
                    "dry_run": False,
                    "rationale": order.rationale,
                }
            )
            return True, f"LIVE BUY {status} oid={oid}"
        except (ApiError, PolySimError, Exception) as exc:
            err_msg = str(exc)[:240]
            log.warning("BUY failed for %s: %s", order.market_id, err_msg)
            self.state.record_trade(
                {
                    "client_order_id": coid,
                    "order_id": "",
                    "market_id": order.market_id,
                    "question": order.question,
                    "outcome": order.outcome,
                    "side": "BUY",
                    "order_mode": order.order_mode,
                    "price": f"{order.price}",
                    "quantity": f"{order.quantity}",
                    "notional_usd": f"{order.notional_usd}",
                    "est_fee_usd": f"{est_fee}",
                    "edge_net": f"{order.edge_net:.4f}",
                    "strategy_type": order.strategy_type,
                    "status": "ERROR",
                    "dry_run": False,
                    "rationale": f"{order.rationale} | ERR: {err_msg}",
                }
            )
            return False, err_msg

    def execute_sell_exit(self, proposal: TradeProposal, shares_held: Decimal) -> tuple[bool, str]:
        self.last_executed_delta = 0
        coid = build_client_order_id(proposal.market_id, "SELL", proposal.outcome)
        qty = shares_held.quantize(Decimal("0.01"))
        notional = (qty * proposal.limit_price).quantize(Decimal("0.01"))
        est_fee = calc_taker_fee(qty, proposal.limit_price, proposal.est_fee_bps)

        if self.cfg.dry_run:
            self.last_executed_delta = self.state.record_trade(
                {
                    "client_order_id": coid,
                    "order_id": "DRY_RUN",
                    "market_id": proposal.market_id,
                    "question": proposal.question,
                    "outcome": proposal.outcome,
                    "side": "SELL",
                    "order_mode": proposal.order_mode,
                    "price": f"{proposal.limit_price}",
                    "quantity": f"{qty}",
                    "notional_usd": f"{notional}",
                    "est_fee_usd": f"{est_fee}",
                    "edge_net": f"{proposal.edge_net:.4f}",
                    "strategy_type": proposal.strategy_type,
                    "status": "DRY_RUN",
                    "dry_run": True,
                    "rationale": proposal.rationale,
                }
            )
            return True, f"DRY_RUN SELL {qty} {proposal.outcome} @ {proposal.limit_price}"

        try:
            if proposal.order_mode == "maker_limit":
                resp = self.client.place_maker_limit_order(
                    market_id=proposal.market_id,
                    side="SELL",
                    outcome=proposal.outcome,
                    price=proposal.limit_price,
                    quantity=qty,
                    tick_size=proposal.tick_size,
                    client_order_id=coid,
                )
            else:
                resp = self.client.place_marketable_limit_order(
                    market_id=proposal.market_id,
                    side="SELL",
                    outcome=proposal.outcome,
                    limit_price=proposal.limit_price,
                    quantity=qty,
                    tick_size=proposal.tick_size,
                    client_order_id=coid,
                )
            status = str(resp.get("status") or "SUBMITTED")
            oid = str(resp.get("order_id") or resp.get("id") or "")
            reported_fee = first_present(resp, "fee")
            self.last_executed_delta = self.state.record_trade(
                {
                    "client_order_id": coid,
                    "order_id": oid,
                    "market_id": proposal.market_id,
                    "question": proposal.question,
                    "outcome": proposal.outcome,
                    "side": "SELL",
                    "order_mode": proposal.order_mode,
                    "price": f"{proposal.limit_price}",
                    "quantity": f"{qty}",
                    "notional_usd": f"{notional}",
                    "est_fee_usd": str(est_fee if reported_fee is None else reported_fee),
                    "filled_quantity": _reported_fill(resp, qty),
                    "edge_net": f"{proposal.edge_net:.4f}",
                    "strategy_type": proposal.strategy_type,
                    "status": status,
                    "dry_run": False,
                    "rationale": proposal.rationale,
                }
            )
            return True, f"LIVE SELL {status} oid={oid}"
        except Exception as exc:
            err_msg = str(exc)[:240]
            log.warning("SELL failed for %s: %s", proposal.market_id, err_msg)
            self.state.record_trade(
                {
                    "client_order_id": coid,
                    "order_id": "",
                    "market_id": proposal.market_id,
                    "question": proposal.question,
                    "outcome": proposal.outcome,
                    "side": "SELL",
                    "order_mode": proposal.order_mode,
                    "price": f"{proposal.limit_price}",
                    "quantity": f"{qty}",
                    "notional_usd": f"{notional}",
                    "est_fee_usd": f"{est_fee}",
                    "edge_net": f"{proposal.edge_net:.4f}",
                    "strategy_type": proposal.strategy_type,
                    "status": "ERROR",
                    "dry_run": False,
                    "rationale": f"{proposal.rationale} | ERR: {err_msg}",
                }
            )
            return False, err_msg

    def apply_order_confirmation(self, order_update: dict[str, Any]) -> int:
        coid = str(order_update.get("client_order_id") or "")
        oid = str(order_update.get("order_id") or order_update.get("id") or "")
        existing = self.state.get_trade_by_identifier(
            client_order_id=coid or None,
            order_id=oid or None,
        )
        if existing is None:
            self.last_executed_delta = 0
            return 0

        requested = to_decimal(existing["quantity"], "0")
        reported_fill = _reported_fill(order_update, requested)
        reported_fee = first_present(order_update, "fee")
        status = str(order_update.get("status") or existing["status"] or "")
        delta = self.state.apply_order_confirmation(
            client_order_id=coid or None,
            order_id=oid or None,
            status=status,
            filled_quantity=reported_fill,
            est_fee_usd=str(reported_fee) if reported_fee is not None else None,
        )
        self.last_executed_delta = delta
        return delta

    def sync_api_fills(
        self,
        *,
        count_since_utc: str | None = None,
        page_size: int = 100,
        overlap: int = 20,
        max_pages: int = 5,
        before_commit_hook: Any | None = None,
    ) -> dict[str, int]:
        known_keys = self.state.get_known_execution_keys()
        prev_sync = self.state.get_sync_state("api_fill_sync") or {}
        prev_parsed = prev_sync.get("parsed") or {}
        backfill_complete = bool(prev_parsed.get("backfill_complete", False))
        backfill_next_offset = int(prev_parsed.get("backfill_next_offset", 0) or 0)
        gap_mode = bool(prev_parsed.get("gap_mode", False))

        step = max(1, page_size - max(0, overlap))
        raw_fills: list[dict[str, Any]] = []
        pages_fetched = 0

        # Phase 1: Always poll head pages starting at offset 0
        head_offset = 0
        head_hit_eof = False
        head_reconnected_to_known = False
        new_head_keys: set[str] = set()
        while pages_fetched < max_pages:
            batch = self.client.get_trade_history(limit=page_size, offset=head_offset)
            pages_fetched += 1
            if not batch:
                head_hit_eof = True
                break
            raw_fills.extend(batch)
            for f in batch:
                k = self.state.execution_key_for_fill(f)
                if k not in known_keys:
                    new_head_keys.add(k)
            if len(batch) < page_size:
                head_hit_eof = True
                break
            tail = batch[overlap:] if 0 < overlap < len(batch) else batch
            if tail and all(self.state.execution_key_for_fill(f) in known_keys for f in tail):
                head_reconnected_to_known = True
                head_offset += step
                break
            head_offset += step

        if head_hit_eof:
            next_backfill_complete = True
            next_backfill_offset = 0
            next_gap_mode = False
        elif backfill_complete and head_reconnected_to_known:
            next_backfill_complete = True
            next_backfill_offset = 0
            next_gap_mode = False
        else:
            # Phase 2: Resume historical backfill or post-pause gap within remaining page budget
            if head_reconnected_to_known:
                active_gap_mode = gap_mode
                resume_offset = (
                    max(0, backfill_next_offset + len(new_head_keys) - max(0, overlap))
                    if backfill_next_offset > 0
                    else head_offset
                )
            else:
                active_gap_mode = True if backfill_complete else gap_mode
                resume_offset = head_offset

            backfill_hit_eof = False
            backfill_reconnected = False
            while pages_fetched < max_pages:
                batch = self.client.get_trade_history(limit=page_size, offset=resume_offset)
                pages_fetched += 1
                if not batch:
                    backfill_hit_eof = True
                    break
                raw_fills.extend(batch)
                if len(batch) < page_size:
                    backfill_hit_eof = True
                    break
                if active_gap_mode:
                    tail = batch[overlap:] if 0 < overlap < len(batch) else batch
                    if tail and all(self.state.execution_key_for_fill(f) in known_keys for f in tail):
                        backfill_reconnected = True
                        break
                resume_offset += step

            if backfill_hit_eof or backfill_reconnected:
                next_backfill_complete = True
                next_backfill_offset = 0
                next_gap_mode = False
            else:
                next_backfill_complete = False
                next_gap_mode = active_gap_mode
                if head_reconnected_to_known:
                    next_backfill_offset = max(backfill_next_offset + len(new_head_keys), head_offset, resume_offset)
                else:
                    next_backfill_offset = max(head_offset, resume_offset)

        candidate_oids: list[str] = []
        seen_oids: set[str] = set()
        seen_in_call: set[str] = set()
        for fill in raw_fills:
            key = self.state.execution_key_for_fill(fill)
            if key in seen_in_call or key in known_keys:
                continue
            seen_in_call.add(key)
            oid = str(fill.get("order_id") or "")
            if oid and oid not in seen_oids:
                seen_oids.add(oid)
                candidate_oids.append(oid)

        for unmatched_oid in self.state.get_unmatched_execution_order_ids(limit=100):
            if unmatched_oid and unmatched_oid not in seen_oids:
                seen_oids.add(unmatched_oid)
                candidate_oids.append(unmatched_oid)

        order_details: dict[str, dict[str, Any]] = {}
        for oid in candidate_oids:
            if oid in order_details:
                continue
            try:
                detail = self.client.get_order(oid)
                if isinstance(detail, dict):
                    order_details[oid] = detail
                    poid = detail.get("parent_order_id")
                    if poid not in (None, "") and str(poid) not in order_details:
                        try:
                            pdetail = self.client.get_order(poid)
                            if isinstance(pdetail, dict):
                                order_details[str(poid)] = pdetail
                        except Exception as exc:
                            log.debug("Failed to fetch parent order %s: %s", poid, exc)
            except Exception as exc:
                log.debug("Failed to fetch order detail %s: %s", oid, exc)

        res = self.state.sync_executions_batch(
            raw_fills,
            order_details,
            count_since_utc=count_since_utc,
            sync_meta={
                "pages_fetched": pages_fetched,
                "raw_fills_seen": len(raw_fills),
                "backfill_complete": next_backfill_complete,
                "backfill_next_offset": next_backfill_offset,
                "gap_mode": next_gap_mode,
            },
            before_commit_hook=before_commit_hook,
        )
        res["backfill_complete"] = int(next_backfill_complete)
        res["backfill_next_offset"] = next_backfill_offset
        return res

    def cancel_stale_order(self, order_row: dict[str, Any]) -> bool:
        oid = order_row.get("order_id") or order_row.get("id")
        if not oid:
            return False
        if self.cfg.dry_run:
            log.info("[DRY_RUN] Would cancel stale order %s", oid)
            return True
        try:
            self.client.cancel_order(oid)
            self.state.update_trade_status_by_order_id(str(oid), "CANCELLED")
            return True
        except Exception as exc:
            log.warning("Failed to cancel stale order %s: %s", oid, exc)
            return False
