"""Deterministic offline regression tests for audit fixes (zero network calls)."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from decimal import Decimal
from types import SimpleNamespace
from typing import Any

import pytest

import bot.market_data as mkt_mod
from bot.execution import ExecutionEngine
from bot.config import BotConfig, _parse_bool
from bot.dashboard import _parse_win_rate_pct, export_dashboard_data
from bot.forecaster import ForecastFailedError, Superforecaster
from bot.market_data import build_market_data_context, estimate_barrier_probabilities
from bot.news import _parse_feed_entries, build_news_query
from bot.orchestrator import _re_evaluate_positions, _update_brier_scores
from bot.overseer import Overseer
from bot.polysim_client import PolySimWrapper
from bot.scanner import MarketScanner, normalize_category
from bot.state import StateStore


@pytest.mark.parametrize("side", ["BUY", "SELL"])
@pytest.mark.parametrize(("fields", "expected"), [
    ({"filled_quantity": "3.25"}, "3.25"),
    ({"size_matched": 0}, "0"),
    ({}, None),
    ({"filled_quantity": "NaN"}, None),
])
def test_journal_records_only_reported_fills(tmp_path, side, fields, expected):
    response = {"status": "FILLED", "order_id": "example", "fee": 0, **fields}
    client = SimpleNamespace(place_marketable_limit_order=lambda **kwargs: response)
    quantity = Decimal("100")
    price = Decimal("0.50")
    order = SimpleNamespace(
        market_id="fixture", outcome="Yes", order_mode="marketable_limit", quantity=quantity,
        price=price, limit_price=price, tick_size=Decimal("0.01"), question="Fixture?",
        notional_usd=quantity * price, est_fee_bps=500, edge_net=Decimal("0"),
        strategy_type="fixture", rationale="test",
    )
    with StateStore(tmp_path / "example.db") as state:
        engine = ExecutionEngine(client, state, SimpleNamespace(dry_run=False))
        if side == "BUY":
            ok, _ = engine.execute_buy(order, tick_size=order.tick_size)
        else:
            ok, _ = engine.execute_sell_exit(order, quantity)
        assert ok
        row = state.get_trade_journal()[0]
        assert Decimal(row["quantity"]) == quantity
        assert row["filled_quantity"] == expected
        assert Decimal(row["est_fee_usd"]) == 0
        state.record_trade(dict(row, status="ERROR", quantity="1", filled_quantity=None, order_id=""))
        after = state.get_trade_journal()[0]
        assert after["quantity"] == row["quantity"]
        assert after["filled_quantity"] == expected
        assert after["status"] == "FILLED"


def test_parse_bool_strict(monkeypatch: pytest.MonkeyPatch) -> None:
    assert _parse_bool(None, True) is True
    assert _parse_bool(None, False) is False
    assert _parse_bool("", True) is True
    assert _parse_bool("   ", False) is False
    assert _parse_bool("true", False) is True
    assert _parse_bool("false", True) is False
    assert _parse_bool(" TRUE ", False) is True

    with pytest.raises(ValueError):
        _parse_bool("treu", True)

    monkeypatch.setenv("DRY_RUN", "treu")
    monkeypatch.setenv("POLYSIM_API_KEY", "x")
    monkeypatch.setenv("GEMINI_API_KEY", "y")
    with pytest.raises(ValueError):
        BotConfig.from_env()


def test_overseer_remaining_quantity_and_zero_price() -> None:
    cfg = BotConfig(polysim_api_key="x", gemini_api_key="y")
    ov = Overseer(cfg)

    # Case A: remaining_quantity present alongside size_matched -> must NOT subtract twice
    exp_a, _, _ = ov.compute_portfolio_exposure(
        positions=[],
        open_orders=[
            {
                "side": "BUY",
                "market_id": "m1",
                "quantity": "100",
                "remaining_quantity": "60",
                "size_matched": "40",
                "price": "0.50",
            }
        ],
        market_categories={"m1": "politics"},
    )
    assert exp_a == Decimal("30.00")

    # Case B: only original quantity + size_matched
    exp_b, _, _ = ov.compute_portfolio_exposure(
        positions=[],
        open_orders=[
            {
                "side": "BUY",
                "market_id": "m1",
                "quantity": "100",
                "size_matched": "40",
                "price": "0.50",
            }
        ],
        market_categories={"m1": "politics"},
    )
    assert exp_b == Decimal("30.00")

    # Case C: explicit remaining_quantity=0 stays 0
    exp_c, _, _ = ov.compute_portfolio_exposure(
        positions=[],
        open_orders=[
            {
                "side": "BUY",
                "market_id": "m1",
                "quantity": "100",
                "remaining_quantity": 0,
                "size_matched": 100,
                "price": "0.50",
            }
        ],
        market_categories={"m1": "politics"},
    )
    assert exp_c == Decimal("0")

    # Case D: position with numeric 0 current_price and current_value stays 0 (never falls back to avg_entry_price)
    exp_zero_pos, _, _ = ov.compute_portfolio_exposure(
        positions=[
            {
                "market_id": "m1",
                "quantity": 100,
                "avg_entry_price": 0.50,
                "current_price": 0,
                "current_value": 0,
            }
        ],
        open_orders=[],
        market_categories={"m1": "politics"},
    )
    assert exp_zero_pos == Decimal("0")

    # Circuit breaker veto text reflects actual configured threshold (-5%)
    from tests.test_math_and_overseer import _make_proposal

    dec = ov.evaluate_buy(
        _make_proposal(),
        equity_usd=Decimal("10000"),
        cash_usd=Decimal("10000"),
        total_exposure_usd=Decimal("0"),
        market_exposure_usd=Decimal("0"),
        category_exposure_usd=Decimal("0"),
        has_open_order_on_market=False,
        circuit_breaker_active=True,
    )
    assert not dec.approved
    assert "-5%" in dec.reason


def test_dashboard_zero_value_and_no_position_fair_value(tmp_path: Any) -> None:
    db_path = tmp_path / "dash.db"
    dash_path = tmp_path / "dashboard_data.json"
    cfg = BotConfig(
        polysim_api_key="x",
        gemini_api_key="y",
        db_path=db_path,
        dashboard_json_path=dash_path,
    )
    fake_client = SimpleNamespace(
        sdk=SimpleNamespace(list_wallets=lambda: [{"kind": "API", "baseline": "50"}]),
        get_equity_history=lambda limit=200: [],
    )
    with StateStore(db_path) as state:
        state.record_forecast(
            {
                "market_id": "mkt-no",
                "question": "Will X happen?",
                "category": "politics",
                "end_date": "2026-12-10T00:00:00Z",
                "market_price": "0.5000",
                "p_blind": "0.2000",
                "p_blended": "0.2000",
                "confidence": "0.8000",
                "catalyst_freshness": "recent_24h",
                "edge_net": "0.3000",
                "strategy_type": "news_lag",
                "resolution_risk": "low",
                "reasoning": {"summary_de": "Test"},
            }
        )
        payload = export_dashboard_data(
            config=cfg,
            client=fake_client,  # type: ignore[arg-type]
            state=state,
            balance={"balance": 50, "total_value": 50},
            portfolio={"total_trades": 1},
            positions=[
                {
                    "market_id": "mkt-no",
                    "outcome": "No",
                    "quantity": 100,
                    "avg_entry_price": 0.50,
                    "current_price": 0,
                    "current_value": 0,
                }
            ],
            market_categories={"mkt-no": "politics"},
            circuit_breaker_active=False,
        )

    assert payload["kpis"]["equity_usd"] == 50.0
    assert payload["kpis"]["positions_value_usd"] == 0.0
    pos = payload["open_positions"][0]
    assert pos["p_yes"] == 0.20
    assert pos["p_blended"] == 0.80


def test_equity_snapshots_beyond_500_points(tmp_path: Any) -> None:
    base_dt = datetime(2026, 11, 1, 0, 0, tzinfo=timezone.utc)
    with StateStore(tmp_path / "eq.db") as state:
        for i in range(1, 502):
            ts = (base_dt + timedelta(minutes=5 * i)).isoformat()
            state.record_equity_snapshot(
                {
                    "ts": ts,
                    "cash_usd": str(10000 + i),
                    "positions_value_usd": "0",
                    "equity_usd": str(10000 + i),
                    "deployed_pct": "0",
                    "unrealized_pnl_usd": "0",
                    "realized_pnl_usd": str(i),
                    "open_positions_count": 0,
                    "circuit_breaker_active": False,
                }
            )
        first = state.get_first_equity_snapshot()
        latest = state.get_latest_equity_snapshot()
        recent = state.get_recent_equity_snapshots(limit=500)

    assert first is not None and first["equity_usd"] == "10001"
    assert latest is not None and latest["equity_usd"] == "10501"
    assert len(recent) == 500
    assert recent[0]["equity_usd"] == "10002"
    assert recent[-1]["equity_usd"] == "10501"


def test_unresolved_market_rotation_and_brier_comparison(tmp_path: Any) -> None:
    with StateStore(tmp_path / "brier.db") as state:
        # 12 unresolved markets; m01 gets 3 duplicate forecasts, m02..m12 get 1 each
        for _ in range(3):
            state.record_forecast(
                {
                    "market_id": "m01",
                    "question": "Market 1?",
                    "category": "politics",
                    "market_price": "0.50",
                    "p_blind": "0.20",
                    "p_blended": "0.20",
                    "confidence": "0.70",
                    "catalyst_freshness": "recent_24h",
                    "edge_net": "0.30",
                    "strategy_type": "news_lag",
                    "resolution_risk": "low",
                    "reasoning": {},
                }
            )
        for idx in range(2, 13):
            state.record_forecast(
                {
                    "market_id": f"m{idx:02d}",
                    "question": f"Market {idx}?",
                    "category": "politics",
                    "market_price": "0.40",
                    "p_blind": "0.80",
                    "p_blended": "0.80",
                    "confidence": "0.70",
                    "catalyst_freshness": "recent_24h",
                    "edge_net": "0.40",
                    "strategy_type": "news_lag",
                    "resolution_risk": "low",
                    "reasoning": {},
                }
            )

        # Round-robin limit=10 reaches m11 & m12 on second batch
        batch1 = state.list_unresolved_forecast_market_ids(limit=10)
        assert len(batch1) == 10
        assert "m12" not in batch1
        for mid in batch1:
            state.mark_forecast_market_checked(mid)
        batch2 = state.list_unresolved_forecast_market_ids(limit=10)
        assert "m12" in batch2

        fake_client = SimpleNamespace(
            get_settlements=lambda limit=100: [],
            get_market=lambda mid: {"resolved_outcome": "Yes"} if mid == "m12" else {},
        )
        updated = _update_brier_scores(fake_client, state)  # type: ignore[arg-type]
        assert updated == 1

        # Resolve m01 as No (3 rows) and verify event-weighted comparison ignores duplicate row weight
        state.update_resolved_market_brier("m01", False)
        comp = state.get_brier_comparison()
        assert comp["unique_markets"] == 2
        assert comp["resolved_rows"] == 4
        assert comp["brier_blended"] == 0.04
        assert comp["brier_blind"] == 0.04
        assert comp["brier_market"] == 0.305


def test_journal_preserves_order_id_on_timeout_and_cancel_status(tmp_path: Any) -> None:
    with StateStore(tmp_path / "journal.db") as state:
        state.record_trade(
            {
                "client_order_id": "psb-retry-1",
                "order_id": "ex-1",
                "market_id": "m1",
                "question": "Q?",
                "outcome": "Yes",
                "side": "BUY",
                "order_mode": "maker_limit",
                "price": "0.50",
                "quantity": "10",
                "notional_usd": "5.00",
                "est_fee_usd": "0.00",
                "edge_net": "0.10",
                "strategy_type": "news_lag",
                "status": "PENDING",
                "dry_run": False,
                "rationale": "Initial submit",
            }
        )
        # Simulated timeout retry with empty order_id and ERROR status must NOT erase ex-1 or PENDING
        state.record_trade(
            {
                "client_order_id": "psb-retry-1",
                "order_id": "",
                "market_id": "m1",
                "question": "Q?",
                "outcome": "Yes",
                "side": "BUY",
                "order_mode": "maker_limit",
                "price": "0.50",
                "quantity": "10",
                "notional_usd": "5.00",
                "est_fee_usd": "0.00",
                "edge_net": "0.10",
                "strategy_type": "news_lag",
                "status": "ERROR",
                "dry_run": False,
                "rationale": "ReadTimeout",
            }
        )
        rows = state.get_trade_journal(limit=10)
        assert rows[0]["order_id"] == "ex-1"
        assert rows[0]["status"] == "PENDING"
        assert "RETRY_ERR" in rows[0]["rationale"]

        changed = state.update_trade_status_by_order_id("ex-1", "CANCELLED")
        assert changed == 1
        assert state.get_trade_journal(limit=10)[0]["status"] == "CANCELLED"


def test_forecaster_rejects_empty_json_and_list(monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = BotConfig(polysim_api_key="x", gemini_api_key="y")
    fc = Superforecaster(cfg)

    for bad_text in ("{}", "[]"):
        monkeypatch.setattr(
            fc.client.models,
            "generate_content",
            lambda **_kw: SimpleNamespace(text=bad_text),
        )
        with pytest.raises(RuntimeError):
            fc.forecast(
                question="Will X happen?",
                description="Official rules",
                end_date_iso="2026-12-10T00:00:00Z",
                market_price_yes=Decimal("0.50"),
                news_articles=[],
            )

    calls = {"n": 0}
    good_json = (
        '{"resolution_trap_risk":"low","resolution_note":"Clear",'
        '"base_rate":0.5,"bull_case":"A","bear_case":"B",'
        '"catalyst_freshness":"recent_24h","p_blind":0.65,'
        '"confidence":0.7,"summary_de":"Valid."}'
    )

    def _flaky_generate(**_kw: Any) -> Any:
        calls["n"] += 1
        if calls["n"] < 3:
            return SimpleNamespace(text="{}")
        return SimpleNamespace(text=good_json)

    monkeypatch.setattr(fc.client.models, "generate_content", _flaky_generate)
    res = fc.forecast(
        question="Will X happen?",
        description="Official rules",
        end_date_iso="2026-12-10T00:00:00Z",
        market_price_yes=Decimal("0.50"),
        news_articles=[],
    )
    assert res.api_attempts == 3
    assert res.p_blind == Decimal("0.6500")


def test_news_unicode_unknown_date_and_category_word_boundary() -> None:
    query = build_news_query("Will Pedro Sánchez open the library?")
    assert "Sánchez" in query

    future_rfc = (datetime.now(timezone.utc) + timedelta(hours=2)).strftime("%a, %d %b %Y %H:%M:%S GMT")
    parsed = _parse_feed_entries(
        SimpleNamespace(
            entries=[
                {"title": "Undated report", "summary": "No timestamp"},
                {"title": "Future stamped report", "published": future_rfc, "summary": "Clock skew"},
            ]
        )
    )
    by_title = {a["title"]: a for a in parsed}
    assert by_title["Undated report"]["age_hours"] is None
    assert by_title["Future stamped report"]["age_hours"] == 0.0
    assert parsed[0]["title"] == "Future stamped report"

    assert normalize_category("politics", "Whether the city builds a bridge") == "politics"
    assert normalize_category("", "Whether the city builds a bridge") != "crypto"


def test_monotonicity_keeps_quantities_and_enforces_horizon() -> None:
    now = datetime.now(timezone.utc)
    fake_client = SimpleNamespace(
        get_orderbook=lambda *_args, **_kw: pytest.fail("Should not fetch orderbook for invalid pairs")
    )
    scanner = MarketScanner(fake_client, BotConfig(polysim_api_key="x", gemini_api_key="y"))  # type: ignore[arg-type]

    merged = {
        "m_early": {
            "condition_id": "m_early",
            "event_group_id": "ev1",
            "question": "Will 2 parks open before November 30?",
            "end_date": (now + timedelta(days=5)).isoformat(),
            "synced_price": "0.75",
            "clob_token_ids": ["t1", "t2"],
            "active": True,
        },
        "m_late_diff_qty": {
            "condition_id": "m_late_diff_qty",
            "event_group_id": "ev1",
            "question": "Will 20 parks open before January 15?",
            "end_date": (now + timedelta(days=15)).isoformat(),
            "synced_price": "0.35",
            "clob_token_ids": ["t3", "t4"],
            "active": True,
        },
        "m_same_early": {
            "condition_id": "m_same_early",
            "event_group_id": "ev2",
            "question": "Will the bridge open before November 30?",
            "end_date": (now + timedelta(days=5)).isoformat(),
            "synced_price": "0.75",
            "clob_token_ids": ["t5", "t6"],
            "active": True,
        },
        "m_same_too_far": {
            "condition_id": "m_same_too_far",
            "event_group_id": "ev2",
            "question": "Will the bridge open before January 15?",
            "end_date": (now + timedelta(days=45)).isoformat(),
            "synced_price": "0.35",
            "clob_token_ids": ["t7", "t8"],
            "active": True,
        },
    }
    hits = scanner._scan_structural_anomalies(
        merged,
        {"ev1": {"market_count": 2}, "ev2": {"market_count": 2}},
        {"m_early": "politics", "m_late_diff_qty": "politics", "m_same_early": "politics", "m_same_too_far": "politics"},
    )
    assert hits == []


def test_crossed_orderbook_rejected() -> None:
    met = PolySimWrapper.parse_book_metrics(
        {
            "bids": [{"price": "0.70", "size": "10"}],
            "asks": [{"price": "0.50", "size": "10"}],
        }
    )
    assert met is None


def test_dashboard_parses_percent_string_win_rate(tmp_path: Any) -> None:
    assert _parse_win_rate_pct("0.0%") == 0.0
    assert _parse_win_rate_pct("62.5%") == 62.5
    assert _parse_win_rate_pct(0.625) == 62.5
    assert _parse_win_rate_pct(None) is None
    assert _parse_win_rate_pct("N/A") is None

    db_path = tmp_path / "wr.db"
    dash_path = tmp_path / "dash.json"
    cfg = BotConfig(
        polysim_api_key="x",
        gemini_api_key="y",
        db_path=db_path,
        dashboard_json_path=dash_path,
    )
    fake_client = SimpleNamespace(
        sdk=SimpleNamespace(list_wallets=lambda: [{"kind": "API", "baseline": "10000"}]),
        get_equity_history=lambda limit=200: [],
    )
    with StateStore(db_path) as state:
        payload = export_dashboard_data(
            config=cfg,
            client=fake_client,  # type: ignore[arg-type]
            state=state,
            balance={"balance": "8361.37", "total_value": "9968.80"},
            portfolio={"total_trades": 51, "win_rate": "0.0%"},
            positions=[],
            market_categories={},
            circuit_breaker_active=False,
        )

    assert payload["kpis"]["win_rate_pct"] == 0.0
    assert payload["kpis"]["total_trades"] == 51


def test_barrier_probability_math_and_context(monkeypatch: pytest.MonkeyPatch) -> None:
    bp = estimate_barrier_probabilities(60614.6, 55000.0, 0.48, 4.2)
    assert bp is not None
    assert 1.85 < bp["z_score"] < 1.95
    assert 0.05 < bp["p_touch"] < 0.07
    assert 0.025 < bp["p_end_cross"] < 0.035

    monkeypatch.setattr(
        mkt_mod,
        "fetch_crypto_snapshot",
        lambda sym: {
            "source": "Kraken",
            "last": 60614.6,
            "low_24h": 59610.7,
            "high_24h": 61533.1,
        }
        if sym == "BTC"
        else None,
    )
    monkeypatch.setattr(mkt_mod, "fetch_crypto_30d_vol", lambda sym: 0.48 if sym == "BTC" else None)

    ctx = build_market_data_context(
        "Will Bitcoin dip to $55,000 in November?",
        "crypto",
        days_remaining=4.2,
    )
    assert "one-touch" in ctx
    assert "sigma" in ctx


def test_overseer_thesis_break_threshold_8pp() -> None:
    cfg = BotConfig(polysim_api_key="x", gemini_api_key="y")
    assert cfg.thesis_break_edge == Decimal("-0.08")
    ov = Overseer(cfg)

    # -5 pp noise (0.84 vs bid 0.89) must NOT trigger thesis-break exit
    no_exit = ov.evaluate_position_exit(
        market_id="btc-55k",
        question="Will Bitcoin dip to $55,000 in November?",
        category="crypto",
        outcome="No",
        shares_held=Decimal("445"),
        avg_entry_price=Decimal("0.8970"),
        best_bid=Decimal("0.89"),
        best_ask=Decimal("0.90"),
        tick_size=Decimal("0.01"),
        min_order_size=Decimal("5"),
        p_true_outcome=Decimal("0.84"),
        fee_rate_bps=500,
    )
    assert no_exit is None

    # -9 pp real collapse (0.80 vs bid 0.89) MUST trigger exit_thesis_break
    real_exit = ov.evaluate_position_exit(
        market_id="btc-55k",
        question="Will Bitcoin dip to $55,000 in November?",
        category="crypto",
        outcome="No",
        shares_held=Decimal("445"),
        avg_entry_price=Decimal("0.8970"),
        best_bid=Decimal("0.89"),
        best_ask=Decimal("0.90"),
        tick_size=Decimal("0.01"),
        min_order_size=Decimal("5"),
        p_true_outcome=Decimal("0.80"),
        fee_rate_bps=500,
    )
    assert real_exit is not None
    assert real_exit.strategy_type == "exit_thesis_break"


def test_annotate_news_does_not_mark_seen_until_committed(tmp_path: Any) -> None:
    arts_in = [
        {"title": "Fed signals pause", "link": "https://example.com/fed-1", "published_at": ""}
    ]
    with StateStore(tmp_path / "news.db") as state:
        arts1, cnt1 = state.annotate_news("mkt-x", arts_in)
        arts2, cnt2 = state.annotate_news("mkt-x", arts_in)
        assert cnt1 == 1 and arts1[0]["is_new"] is True
        assert cnt2 == 1 and arts2[0]["is_new"] is True

        inserted = state.mark_news_seen("mkt-x", arts1)
        assert inserted == 1

        arts3, cnt3 = state.annotate_news("mkt-x", arts_in)
        assert cnt3 == 0 and arts3[0]["is_new"] is False


def test_overseer_event_group_cap_prevents_correlated_double_stack() -> None:
    from tests.test_math_and_overseer import _make_proposal

    cfg = BotConfig(polysim_api_key="x", gemini_api_key="y")
    ov = Overseer(cfg)
    dec = ov.evaluate_buy(
        _make_proposal(market_id="mkt-puma", price="0.40", p_true="0.60", edge="0.20"),
        equity_usd=Decimal("10000"),
        cash_usd=Decimal("9000"),
        total_exposure_usd=Decimal("700"),
        market_exposure_usd=Decimal("0"),
        category_exposure_usd=Decimal("700"),
        has_open_order_on_market=False,
        circuit_breaker_active=False,
        event_group_exposure_usd=Decimal("700"),
    )
    assert not dec.approved
    assert "event_rem" in dec.reason


def test_dashboard_brier_identical_methods_give_identical_scores(tmp_path: Any) -> None:
    db_path = tmp_path / "brier_eq.db"
    dash_path = tmp_path / "dash.json"
    cfg = BotConfig(
        polysim_api_key="x",
        gemini_api_key="y",
        db_path=db_path,
        dashboard_json_path=dash_path,
    )
    fake_client = SimpleNamespace(
        sdk=SimpleNamespace(list_wallets=lambda: [{"kind": "API", "baseline": "10000"}]),
        get_equity_history=lambda limit=200: [],
    )
    with StateStore(db_path) as state:
        # Market A: 1 initial forecast (0.20) + 4 updated forecasts (0.60), identical across all 3 methods
        for p_val in ("0.20", "0.60", "0.60", "0.60", "0.60"):
            state.record_forecast(
                {
                    "market_id": "mkt-a",
                    "question": "Market A?",
                    "category": "politics",
                    "market_price": p_val,
                    "p_blind": p_val,
                    "p_blended": p_val,
                    "confidence": "0.70",
                    "catalyst_freshness": "recent_24h",
                    "edge_net": "0.00",
                    "strategy_type": "news_lag",
                    "resolution_risk": "low",
                    "reasoning": {},
                }
            )
        # Market B: 1 forecast (0.80), identical across all 3 methods
        state.record_forecast(
            {
                "market_id": "mkt-b",
                "question": "Market B?",
                "category": "politics",
                "market_price": "0.80",
                "p_blind": "0.80",
                "p_blended": "0.80",
                "confidence": "0.70",
                "catalyst_freshness": "recent_24h",
                "edge_net": "0.00",
                "strategy_type": "news_lag",
                "resolution_risk": "low",
                "reasoning": {},
            }
        )
        state.update_resolved_market_brier("mkt-a", False)
        state.update_resolved_market_brier("mkt-b", True)

        payload = export_dashboard_data(
            config=cfg,
            client=fake_client,  # type: ignore[arg-type]
            state=state,
            balance={"balance": "10000", "total_value": "10000"},
            portfolio={"total_trades": 0},
            positions=[],
            market_categories={},
            circuit_breaker_active=False,
        )

    kpis = payload["kpis"]
    assert kpis["brier_score"] == 0.04
    assert kpis["brier_blind_score"] == 0.04
    assert kpis["brier_market_score"] == 0.04
    assert kpis["brier_resolved_count"] == 6
    assert kpis["brier_unique_markets"] == 2


def test_forecaster_failed_attempts_exposed_on_exception(monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = BotConfig(polysim_api_key="x", gemini_api_key="y")
    fc = Superforecaster(cfg)
    monkeypatch.setattr(
        fc.client.models,
        "generate_content",
        lambda **_kw: SimpleNamespace(text="{}"),
    )
    with pytest.raises(ForecastFailedError) as exc_info:
        fc.forecast(
            question="Will X happen?",
            description="Official rules",
            end_date_iso="2026-12-10T00:00:00Z",
            market_price_yes=Decimal("0.50"),
            news_articles=[],
        )
    assert exc_info.value.api_attempts == 3


def test_trades_executed_ignores_dry_run_and_pending(tmp_path: Any) -> None:
    quantity = Decimal("100.00")
    price = Decimal("0.40")
    order = SimpleNamespace(
        market_id="mkt-exec-guard",
        outcome="Yes",
        order_mode="maker_limit",
        quantity=quantity,
        price=price,
        limit_price=price,
        tick_size=Decimal("0.01"),
        question="Fixture execution guard?",
        notional_usd=quantity * price,
        est_fee_bps=0,
        edge_net=Decimal("0.08"),
        strategy_type="news_lag",
        rationale="test",
    )

    with StateStore(tmp_path / "exec_guard.db") as state:
        dry_engine = ExecutionEngine(SimpleNamespace(), state, BotConfig(polysim_api_key="x", gemini_api_key="y", dry_run=True))  # type: ignore[arg-type]
        ok_buy_dry, _ = dry_engine.execute_buy(order, tick_size=order.tick_size)
        assert ok_buy_dry is True
        assert dry_engine.last_executed_delta == 0

        ok_sell_dry, _ = dry_engine.execute_sell_exit(order, quantity)
        assert ok_sell_dry is True
        assert dry_engine.last_executed_delta == 0

        for resp in (
            {"status": "PENDING", "order_id": "oid-p"},
            {"status": "FILLED", "order_id": "oid-no-fill"},
            {"status": "FILLED", "order_id": "oid-zero", "filled_quantity": "0"},
            {"status": "FILLED", "order_id": "oid-part", "filled_quantity": "3.25"},
        ):
            client = SimpleNamespace(
                place_maker_limit_order=lambda **_kw: resp,
                place_marketable_limit_order=lambda **_kw: resp,
            )
            live_engine = ExecutionEngine(client, state, BotConfig(polysim_api_key="x", gemini_api_key="y", dry_run=False))  # type: ignore[arg-type]
            ok_buy, _ = live_engine.execute_buy(order, tick_size=order.tick_size)
            assert ok_buy is True
            assert live_engine.last_executed_delta == 0

            ok_sell, _ = live_engine.execute_sell_exit(order, quantity)
            assert ok_sell is True
            assert live_engine.last_executed_delta == 0

        # Also verify _re_evaluate_positions uses execution.last_executed_delta
        def make_fake_client(order_resp: dict[str, Any]) -> Any:
            return SimpleNamespace(
                get_orderbook=lambda _mid, outcome="Yes", depth=10: {
                    "token_id": "tok-1",
                    "bids": [{"price": "0.90", "size": "200"}],
                    "asks": [{"price": "0.91", "size": "200"}],
                },
                parse_book_metrics=PolySimWrapper.parse_book_metrics,
                get_fee_rate_bps=lambda _tid: 0,
                place_maker_limit_order=lambda **_kw: order_resp,
                place_marketable_limit_order=lambda **_kw: order_resp,
            )

        state.record_forecast(
            {
                "market_id": "mkt-pos",
                "question": "",
                "category": "politics",
                "market_price": "0.90",
                "p_blind": "0.85",
                "p_blended": "0.88",
                "confidence": "0.80",
                "catalyst_freshness": "none",
                "edge_net": "0.00",
                "strategy_type": "news_lag",
                "resolution_risk": "low",
                "reasoning": {},
            }
        )
        pos_list = [
            {
                "market_id": "mkt-pos",
                "outcome": "Yes",
                "quantity": "10.00",
                "avg_entry_price": "0.50",
            }
        ]
        cfg_live = BotConfig(polysim_api_key="x", gemini_api_key="y", dry_run=False)
        overseer = Overseer(cfg_live)
        forecaster = SimpleNamespace()

        c_pending = make_fake_client({"status": "PENDING", "order_id": "exit-1"})
        _llm, att1, exec1 = _re_evaluate_positions(
            cfg=cfg_live,
            client=c_pending,  # type: ignore[arg-type]
            state=state,
            forecaster=forecaster,  # type: ignore[arg-type]
            overseer=overseer,
            execution=ExecutionEngine(c_pending, state, cfg_live),  # type: ignore[arg-type]
            positions=pos_list,
            market_categories={"mkt-pos": "politics"},
        )
        assert att1 == 1 and exec1 == 0

        cfg_dry = BotConfig(polysim_api_key="x", gemini_api_key="y", dry_run=True)
        _llm, att2, exec2 = _re_evaluate_positions(
            cfg=cfg_dry,
            client=c_pending,  # type: ignore[arg-type]
            state=state,
            forecaster=forecaster,  # type: ignore[arg-type]
            overseer=Overseer(cfg_dry),
            execution=ExecutionEngine(c_pending, state, cfg_dry),  # type: ignore[arg-type]
            positions=pos_list,
            market_categories={"mkt-pos": "politics"},
        )
        assert att2 == 1 and exec2 == 0

        c_filled = make_fake_client({"status": "FILLED", "order_id": "exit-2", "filled_quantity": "10.00"})
        _llm, att3, exec3 = _re_evaluate_positions(
            cfg=cfg_live,
            client=c_filled,  # type: ignore[arg-type]
            state=state,
            forecaster=forecaster,  # type: ignore[arg-type]
            overseer=overseer,
            execution=ExecutionEngine(c_filled, state, cfg_live),  # type: ignore[arg-type]
            positions=pos_list,
            market_categories={"mkt-pos": "politics"},
        )
        assert att3 == 1 and exec3 == 1


def test_trades_executed_lifecycle_partial_full_and_idempotent(tmp_path: Any) -> None:
    quantity = Decimal("100.00")
    price = Decimal("0.50")
    order = SimpleNamespace(
        market_id="mkt-lifecycle",
        outcome="Yes",
        order_mode="maker_limit",
        quantity=quantity,
        price=price,
        limit_price=price,
        tick_size=Decimal("0.01"),
        question="Lifecycle order test?",
        notional_usd=quantity * price,
        est_fee_bps=0,
        edge_net=Decimal("0.10"),
        strategy_type="news_lag",
        rationale="lifecycle",
    )
    client = SimpleNamespace(
        place_maker_limit_order=lambda **_kw: {
            "status": "PENDING",
            "order_id": "oid-life-1",
            "filled_quantity": "0",
            "fee": 0,
        }
    )

    with StateStore(tmp_path / "lifecycle.db") as state:
        engine = ExecutionEngine(client, state, BotConfig(polysim_api_key="x", gemini_api_key="y", dry_run=False))  # type: ignore[arg-type]
        trades_executed = 0

        # 1. Order accepted as PENDING -> counter remains 0
        ok, _ = engine.execute_buy(order, tick_size=order.tick_size)
        assert ok is True
        trades_executed += engine.last_executed_delta
        assert trades_executed == 0

        row = state.get_trade_journal()[0]
        coid = row["client_order_id"]

        # 2. Partial fill -> counter remains 0, journal updates fill & status
        trades_executed += engine.apply_order_confirmation(
            {
                "client_order_id": coid,
                "order_id": "oid-life-1",
                "status": "PARTIALLY_FILLED",
                "filled_quantity": "40",
                "fee": 0,
            }
        )
        assert trades_executed == 0
        row = state.get_trade_journal()[0]
        assert row["status"] == "PARTIALLY_FILLED"
        assert row["filled_quantity"] == "40"

        # 3. Repeated identical partial confirmation -> counter remains 0
        trades_executed += engine.apply_order_confirmation(
            {
                "client_order_id": coid,
                "order_id": "oid-life-1",
                "status": "PARTIALLY_FILLED",
                "filled_quantity": "40",
                "fee": 0,
            }
        )
        assert trades_executed == 0

        # 4. Full fill later -> counter increments once to 1
        trades_executed += engine.apply_order_confirmation(
            {
                "client_order_id": coid,
                "order_id": "oid-life-1",
                "status": "FILLED",
                "filled_quantity": "100.00",
                "fee": 0,
            }
        )
        assert trades_executed == 1
        row = state.get_trade_journal()[0]
        assert row["status"] == "FILLED"
        assert row["filled_quantity"] == "100.00"

        # 5. Repeated identical full confirmation -> counter stays 1
        trades_executed += engine.apply_order_confirmation(
            {
                "client_order_id": coid,
                "order_id": "oid-life-1",
                "status": "FILLED",
                "filled_quantity": "100.00",
                "fee": 0,
            }
        )
        assert trades_executed == 1

        # 6. Out-of-order stale PENDING/partial confirmation cannot downgrade or recount
        trades_executed += engine.apply_order_confirmation(
            {
                "client_order_id": coid,
                "order_id": "oid-life-1",
                "status": "PARTIALLY_FILLED",
                "filled_quantity": "40",
            }
        )
        assert trades_executed == 1
        row = state.get_trade_journal()[0]
        assert row["status"] == "FILLED"
        assert row["filled_quantity"] == "100.00"


def test_fully_executed_counted_once_across_cancel_and_restart(tmp_path: Any) -> None:
    db_path = tmp_path / "restart_counter.db"
    quantity = Decimal("100.00")
    price = Decimal("0.50")
    order = SimpleNamespace(
        market_id="mkt-restart",
        outcome="Yes",
        order_mode="maker_limit",
        quantity=quantity,
        price=price,
        limit_price=price,
        tick_size=Decimal("0.01"),
        question="Restart counter invariant?",
        notional_usd=quantity * price,
        est_fee_bps=0,
        edge_net=Decimal("0.10"),
        strategy_type="news_lag",
        rationale="restart-test",
    )
    cfg = BotConfig(polysim_api_key="x", gemini_api_key="y", dry_run=False)
    deltas: list[int] = []

    client_1 = SimpleNamespace(
        place_maker_limit_order=lambda **_kw: {
            "status": "PENDING",
            "order_id": "oid-restart-1",
            "filled_quantity": "0",
            "fee": 0,
        }
    )
    with StateStore(db_path) as state1:
        eng1 = ExecutionEngine(client_1, state1, cfg)  # type: ignore[arg-type]
        ok, _ = eng1.execute_buy(order, tick_size=order.tick_size)
        assert ok is True
        deltas.append(eng1.last_executed_delta)

        row1 = state1.get_trade_journal()[0]
        coid = row1["client_order_id"]

        deltas.append(
            eng1.apply_order_confirmation(
                {
                    "client_order_id": coid,
                    "order_id": "oid-restart-1",
                    "status": "FILLED",
                    "filled_quantity": "100.00",
                    "fee": 0,
                }
            )
        )
        first_row = state1.get_trade_journal()[0]
        first_exec_at = first_row["fully_executed_at"]
        assert first_exec_at is not None
        assert first_row["fully_executed_origin"] == "live"

    # Simulate process restart: reopen SQLite DB and create fresh ExecutionEngine
    client_2 = SimpleNamespace()
    with StateStore(db_path) as state2:
        eng2 = ExecutionEngine(client_2, state2, cfg)  # type: ignore[arg-type]
        deltas.append(
            eng2.apply_order_confirmation(
                {
                    "client_order_id": coid,
                    "order_id": "oid-restart-1",
                    "status": "CANCELLED",
                }
            )
        )
        deltas.append(
            eng2.apply_order_confirmation(
                {
                    "client_order_id": coid,
                    "order_id": "oid-restart-1",
                    "status": "FILLED",
                    "filled_quantity": "100.00",
                    "fee": 0,
                }
            )
        )
        final_row = state2.get_trade_journal()[0]
        assert deltas == [0, 1, 0, 0]
        assert final_row["fully_executed_at"] == first_exec_at
        assert final_row["status"] == "FILLED"
        assert final_row["fully_executed_origin"] == "live"


def test_cancel_stale_order_preserves_confirmed_full_execution(tmp_path: Any) -> None:
    db_path = tmp_path / "cancel_stale_counter.db"
    quantity = Decimal("50.00")
    price = Decimal("0.40")
    order = SimpleNamespace(
        market_id="mkt-stale-guard",
        outcome="Yes",
        order_mode="maker_limit",
        quantity=quantity,
        price=price,
        limit_price=price,
        tick_size=Decimal("0.01"),
        question="Cancel stale preserves execution?",
        notional_usd=quantity * price,
        est_fee_bps=0,
        edge_net=Decimal("0.09"),
        strategy_type="news_lag",
        rationale="stale-test",
    )
    cfg = BotConfig(polysim_api_key="x", gemini_api_key="y", dry_run=False)
    cancelled_ids: list[Any] = []
    client = SimpleNamespace(
        place_maker_limit_order=lambda **_kw: {
            "status": "PENDING",
            "order_id": "oid-stale-1",
            "filled_quantity": "0",
            "fee": 0,
        },
        cancel_order=lambda oid: cancelled_ids.append(oid) or {"status": "CANCELLED"},
    )

    with StateStore(db_path) as state:
        engine = ExecutionEngine(client, state, cfg)  # type: ignore[arg-type]
        deltas: list[int] = []

        ok, _ = engine.execute_buy(order, tick_size=order.tick_size)
        assert ok is True
        deltas.append(engine.last_executed_delta)

        row = state.get_trade_journal()[0]
        coid = row["client_order_id"]

        deltas.append(
            engine.apply_order_confirmation(
                {
                    "client_order_id": coid,
                    "order_id": "oid-stale-1",
                    "status": "FILLED",
                    "filled_quantity": "50.00",
                    "fee": 0,
                }
            )
        )
        exec_at = state.get_trade_journal()[0]["fully_executed_at"]
        assert exec_at is not None

        assert engine.cancel_stale_order({"order_id": "oid-stale-1"}) is True
        assert cancelled_ids == ["oid-stale-1"]

        after_cancel = state.get_trade_journal()[0]
        assert after_cancel["status"] == "FILLED"
        assert after_cancel["fully_executed_at"] == exec_at

        last_delta = engine.apply_order_confirmation(
            {
                "client_order_id": coid,
                "order_id": "oid-stale-1",
                "status": "FILLED",
                "filled_quantity": "50.00",
                "fee": 0,
            }
        )
        deltas.append(last_delta)

        final_row = state.get_trade_journal()[0]
        assert last_delta == 0
        assert sum(deltas) == 1
        assert final_row["status"] == "FILLED"
        assert final_row["fully_executed_at"] == exec_at


def test_migration_marks_proven_legacy_fill_without_new_delta(tmp_path: Any) -> None:
    import sqlite3

    db_path = tmp_path / "legacy_migrate.db"
    cfg = BotConfig(polysim_api_key="x", gemini_api_key="y", dry_run=False)

    # Create DB and downgrade trade_journal schema to simulate pre-update database
    with StateStore(db_path):
        pass

    con = sqlite3.connect(str(db_path))
    con.execute("ALTER TABLE trade_journal DROP COLUMN fully_executed_origin")
    con.execute("ALTER TABLE trade_journal DROP COLUMN fully_executed_at")
    ts_a = "2026-11-28T10:00:00+00:00"
    ts_b = "2026-11-28T11:00:00+00:00"
    for idx, (coid, oid, ts_val, filled_val) in enumerate(
        [
            ("legacy-coid-a", "legacy-oid-a", ts_a, "100.00"),
            ("legacy-coid-b", "legacy-oid-b", ts_b, None),
        ],
        start=1,
    ):
        con.execute(
            """
            INSERT INTO trade_journal (
                ts, client_order_id, order_id, market_id, question, outcome,
                side, order_mode, price, quantity, notional_usd, est_fee_usd,
                edge_net, strategy_type, status, dry_run, rationale, filled_quantity
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                ts_val,
                coid,
                oid,
                f"mkt-leg-{idx}",
                f"Legacy Q{idx}?",
                "Yes",
                "BUY",
                "maker_limit",
                "0.50",
                "100.00",
                "50.00",
                "0",
                "0.08",
                "news_lag",
                "FILLED",
                0,
                "legacy",
                filled_val,
            ),
        )
    con.commit()
    con.close()

    # Re-open triggers one-time migration
    with StateStore(db_path) as state1:
        row_a = state1.get_trade_by_identifier(client_order_id="legacy-coid-a")
        row_b = state1.get_trade_by_identifier(client_order_id="legacy-coid-b")
        assert row_a is not None and row_b is not None
        assert row_a["fully_executed_at"] == ts_a
        assert row_a["fully_executed_origin"] == "migration"
        assert row_b["fully_executed_at"] is None

        engine = ExecutionEngine(SimpleNamespace(), state1, cfg)  # type: ignore[arg-type]
        delta_repeat = engine.apply_order_confirmation(
            {
                "client_order_id": "legacy-coid-a",
                "order_id": "legacy-oid-a",
                "status": "FILLED",
                "filled_quantity": "100.00",
                "fee": 0,
            }
        )
        assert delta_repeat == 0

    # Second open must not re-run migration or mark row B
    with StateStore(db_path) as state2:
        row_b_again = state2.get_trade_by_identifier(client_order_id="legacy-coid-b")
        assert row_b_again is not None
        assert row_b_again["fully_executed_at"] is None


def test_dec6_fill_sync_overlapping_pages_restart_and_crash_recovery(tmp_path: Any) -> None:
    import json
    from pathlib import Path

    fixture_path = Path(__file__).resolve().parent / "fixtures" / "dec6_no_order_evidence.json"
    fixture = json.loads(fixture_path.read_text(encoding="utf-8"))
    orders_by_id = fixture["orders_by_id"]
    fills_desc = sorted(fixture["fills"], key=lambda x: str(x["filled_at"]), reverse=True)
    assert len(fills_desc) == 2

    def fake_history(*, limit: int = 100, offset: int = 0) -> list[dict[str, Any]]:
        return fills_desc[offset : offset + limit]

    def fake_get_order(oid: Any) -> dict[str, Any]:
        return dict(orders_by_id[str(oid)])

    fake_client = SimpleNamespace(get_trade_history=fake_history, get_order=fake_get_order)
    cfg = BotConfig(polysim_api_key="x", gemini_api_key="y", dry_run=False)
    db_path = tmp_path / "dec6_sync.db"

    with StateStore(db_path) as state:
        # Seed the two original Dec-6-NO journal intents without confirmed fills
        for p_oid, req_qty in (("1736422", "1555.32"), ("1736454", "487.86")):
            p_ord = orders_by_id[p_oid]
            state.record_trade(
                {
                    "ts": p_ord["created_at"],
                    "client_order_id": p_ord["client_order_id"],
                    "order_id": p_oid,
                    "market_id": p_ord["market_id"],
                    "question": "Next Israeli government formed by December 6, 2026?",
                    "outcome": "No",
                    "side": "BUY",
                    "order_mode": "marketable_limit",
                    "price": "0.53",
                    "quantity": req_qty,
                    "notional_usd": str((Decimal(req_qty) * Decimal("0.53")).quantize(Decimal("0.01"))),
                    "est_fee_usd": "0.00",
                    "edge_net": "0.15",
                    "strategy_type": "news_lag",
                    "status": "PENDING",
                    "dry_run": False,
                    "rationale": "dec6 fixture seed",
                }
            )

        engine = ExecutionEngine(fake_client, state, cfg)  # type: ignore[arg-type]

        # 1. Simulate crash right before commit -> full SQLite rollback
        def crash_before_commit() -> None:
            raise RuntimeError("simulated crash before commit")

        with pytest.raises(RuntimeError, match="simulated crash"):
            engine.sync_api_fills(
                page_size=2,
                overlap=1,
                before_commit_hook=crash_before_commit,
            )

        assert state.get_trade_executions() == []
        assert state.get_sync_state("api_fill_sync") is None
        for p_oid in ("1736422", "1736454"):
            j = state.get_trade_by_identifier(order_id=p_oid)
            assert j is not None and j["filled_quantity"] is None and j["fully_executed_at"] is None

        # 2. Run overlapping pages twice -> exact attribution & idempotency
        res1 = engine.sync_api_fills(page_size=2, overlap=1)
        res2 = engine.sync_api_fills(page_size=2, overlap=1)
        assert res1["new_executions"] == 2
        assert res1["fully_executed_delta"] == 0
        assert res2["new_executions"] == 0
        assert res2["fully_executed_delta"] == 0

    # 3. Close DB, reopen (simulated restart), re-run overlapping pages
    with StateStore(db_path) as state_reopened:
        engine2 = ExecutionEngine(fake_client, state_reopened, cfg)  # type: ignore[arg-type]
        res3 = engine2.sync_api_fills(page_size=2, overlap=1)
        assert res3["new_executions"] == 0
        assert res3["fully_executed_delta"] == 0

        execs = state_reopened.get_trade_executions()
        assert len(execs) == 2
        assert all(e["attribution_status"] == "matched" for e in execs)
        total_shares = sum(Decimal(str(e["quantity"])) for e in execs)
        total_fees = sum(Decimal(str(e["fee_usd"])) for e in execs)
        assert total_shares == Decimal("368.8800")
        assert total_fees == Decimal("0.92")

        j1 = state_reopened.get_trade_by_identifier(order_id="1736422")
        j2 = state_reopened.get_trade_by_identifier(order_id="1736454")
        assert j1 is not None and j2 is not None
        assert Decimal(j1["filled_quantity"]) == Decimal("187.50")
        assert Decimal(j2["filled_quantity"]) == Decimal("181.38")
        assert Decimal(j1["est_fee_usd"]) == Decimal("0.47")
        assert Decimal(j2["est_fee_usd"]) == Decimal("0.45")
        assert j1["status"] == "CANCELLED"
        assert j2["status"] == "CANCELLED"
        assert j1["fully_executed_at"] is None
        assert j2["fully_executed_at"] is None
        assert state_reopened.get_sync_state("api_fill_sync") is not None


def test_historical_november_full_fill_keeps_date_and_zero_december_delta(tmp_path: Any) -> None:
    db_path = tmp_path / "hist_vs_dec_sync.db"
    cfg = BotConfig(polysim_api_key="x", gemini_api_key="y", dry_run=False)
    nov_fill_ts = "2026-11-28T14:00:00+00:00"
    dec_fill_ts = "2026-12-01T02:00:00+00:00"

    fills = [
        {
            "order_id": 9002,
            "market_id": "mkt-dec",
            "side": "BUY",
            "outcome": "Yes",
            "price": "0.5000",
            "quantity": "50.0000",
            "notional": "25.00",
            "fee": "0.00",
            "status": "FILLED",
            "filled_at": dec_fill_ts,
            "created_at": dec_fill_ts,
        },
        {
            "order_id": 9001,
            "market_id": "mkt-nov",
            "side": "BUY",
            "outcome": "Yes",
            "price": "0.4000",
            "quantity": "100.0000",
            "notional": "40.00",
            "fee": "0.00",
            "status": "FILLED",
            "filled_at": nov_fill_ts,
            "created_at": nov_fill_ts,
        },
    ]
    orders_map = {
        "9001": {"order_id": 9001, "parent_order_id": None, "client_order_id": "nov-coid", "status": "FILLED"},
        "9002": {"order_id": 9002, "parent_order_id": None, "client_order_id": "dec-coid", "status": "FILLED"},
    }
    fake_client = SimpleNamespace(
        get_trade_history=lambda *, limit=100, offset=0: fills[offset : offset + limit],
        get_order=lambda oid: dict(orders_map[str(oid)]),
    )

    with StateStore(db_path) as state:
        state.record_trade(
            {
                "ts": "2026-11-28T13:55:00+00:00",
                "client_order_id": "nov-coid",
                "order_id": "9001",
                "market_id": "mkt-nov",
                "question": "Nov Market?",
                "outcome": "Yes",
                "side": "BUY",
                "order_mode": "maker_limit",
                "price": "0.40",
                "quantity": "100.00",
                "notional_usd": "40.00",
                "est_fee_usd": "0",
                "edge_net": "0.10",
                "strategy_type": "news_lag",
                "status": "PENDING",
                "dry_run": False,
                "rationale": "nov order",
            }
        )
        state.record_trade(
            {
                "ts": "2026-12-01T01:55:00+00:00",
                "client_order_id": "dec-coid",
                "order_id": "9002",
                "market_id": "mkt-dec",
                "question": "Dec Market?",
                "outcome": "Yes",
                "side": "BUY",
                "order_mode": "maker_limit",
                "price": "0.50",
                "quantity": "50.00",
                "notional_usd": "25.00",
                "est_fee_usd": "0",
                "edge_net": "0.10",
                "strategy_type": "news_lag",
                "status": "PENDING",
                "dry_run": False,
                "rationale": "dec order",
            }
        )

        engine = ExecutionEngine(fake_client, state, cfg)  # type: ignore[arg-type]
        res = engine.sync_api_fills(count_since_utc="2026-12-01T00:00:00+00:00")
        assert res["new_executions"] == 2
        assert res["fully_executed_delta"] == 1

        nov_row = state.get_trade_by_identifier(client_order_id="nov-coid")
        dec_row = state.get_trade_by_identifier(client_order_id="dec-coid")
        assert nov_row is not None and dec_row is not None
        assert nov_row["fully_executed_at"] == nov_fill_ts
        assert nov_row["fully_executed_origin"] == "historical_import"
        assert dec_row["fully_executed_at"] == dec_fill_ts
        assert dec_row["fully_executed_origin"] == "fill_sync"

    with StateStore(db_path) as state_reopen:
        engine2 = ExecutionEngine(fake_client, state_reopen, cfg)  # type: ignore[arg-type]
        res_again = engine2.sync_api_fills(count_since_utc="2026-12-01T00:00:00+00:00")
        assert res_again["new_executions"] == 0
        assert res_again["fully_executed_delta"] == 0


def test_fill_sync_resumable_backfill_reaches_all_620_fills(tmp_path: Any) -> None:
    fills_desc = [
        {
            "order_id": 20000 - i,
            "market_id": f"mkt-{i % 15}",
            "side": "BUY" if i % 2 == 0 else "SELL",
            "outcome": "Yes",
            "price": "0.5000",
            "quantity": "10.0000",
            "notional": "5.00",
            "fee": "0.00",
            "status": "FILLED",
            "filled_at": f"2026-11-{(i % 28) + 1:02d}T12:00:00+00:00",
            "created_at": f"2026-11-{(i % 28) + 1:02d}T12:00:00+00:00",
        }
        for i in range(620)
    ]
    fake_client = SimpleNamespace(
        get_trade_history=lambda *, limit=100, offset=0: fills_desc[offset : offset + limit],
        get_order=lambda oid: {"order_id": oid, "parent_order_id": None, "status": "FILLED"},
    )
    # Also verify read-only sync works when dry_run=True
    cfg = BotConfig(polysim_api_key="x", gemini_api_key="y", dry_run=True)
    db_path = tmp_path / "backfill_620.db"

    with StateStore(db_path) as state:
        engine = ExecutionEngine(fake_client, state, cfg)  # type: ignore[arg-type]

        r1 = engine.sync_api_fills()
        assert r1["new_executions"] == 420
        assert r1["backfill_complete"] == 0
        assert state.conn.execute("SELECT COUNT(*) FROM trade_executions").fetchone()[0] == 420

        r2 = engine.sync_api_fills()
        assert r2["new_executions"] == 200
        assert r2["backfill_complete"] == 1
        assert state.conn.execute("SELECT COUNT(*) FROM trade_executions").fetchone()[0] == 620

        r3 = engine.sync_api_fills()
        assert r3["new_executions"] == 0
        assert r3["backfill_complete"] == 1
        assert state.conn.execute("SELECT COUNT(*) FROM trade_executions").fetchone()[0] == 620


def test_dec6_fill_sync_retries_missing_order_details_on_next_run(tmp_path: Any) -> None:
    import json
    from pathlib import Path

    fixture_path = Path(__file__).resolve().parent / "fixtures" / "dec6_no_order_evidence.json"
    fixture = json.loads(fixture_path.read_text(encoding="utf-8"))
    orders_by_id = fixture["orders_by_id"]
    fills_desc = sorted(fixture["fills"], key=lambda x: str(x["filled_at"]), reverse=True)

    details_available = {"ok": False}

    def fake_get_order(oid: Any) -> dict[str, Any]:
        if not details_available["ok"]:
            raise RuntimeError("temporary order endpoint error")
        return dict(orders_by_id[str(oid)])

    fake_client = SimpleNamespace(
        get_trade_history=lambda *, limit=100, offset=0: fills_desc[offset : offset + limit],
        get_order=fake_get_order,
    )
    cfg = BotConfig(polysim_api_key="x", gemini_api_key="y", dry_run=False)
    db_path = tmp_path / "dec6_retry.db"

    with StateStore(db_path) as state:
        for p_oid, req_qty in (("1736422", "1555.32"), ("1736454", "487.86")):
            p_ord = orders_by_id[p_oid]
            state.record_trade(
                {
                    "ts": p_ord["created_at"],
                    "client_order_id": p_ord["client_order_id"],
                    "order_id": p_oid,
                    "market_id": p_ord["market_id"],
                    "question": "Next Israeli government formed by December 6, 2026?",
                    "outcome": "No",
                    "side": "BUY",
                    "order_mode": "marketable_limit",
                    "price": "0.53",
                    "quantity": req_qty,
                    "notional_usd": str((Decimal(req_qty) * Decimal("0.53")).quantize(Decimal("0.01"))),
                    "est_fee_usd": "0.00",
                    "edge_net": "0.15",
                    "strategy_type": "news_lag",
                    "status": "PENDING",
                    "dry_run": False,
                    "rationale": "dec6 retry seed",
                }
            )

        engine = ExecutionEngine(fake_client, state, cfg)  # type: ignore[arg-type]

        # Run 1: order detail endpoint fails -> 2 unmatched rows stored, no parent_order_id yet
        r1 = engine.sync_api_fills()
        assert r1["new_executions"] == 2
        execs1 = state.get_trade_executions()
        assert len(execs1) == 2
        assert all(e["parent_order_id"] is None for e in execs1)
        assert all(e["attribution_status"] == "unmatched" for e in execs1)

        # Run 2: order details now succeed -> both existing rows get repaired cleanly
        details_available["ok"] = True
        r2 = engine.sync_api_fills()
        assert r2["new_executions"] == 0
        assert r2["attributions_repaired"] == 2
        assert r2["journal_updates"] == 2
        assert r2["fully_executed_delta"] == 0

        execs2 = sorted(state.get_trade_executions(), key=lambda r: int(r["order_id"]))
        assert len(execs2) == 2
        assert [str(e["parent_order_id"]) for e in execs2] == ["1736422", "1736454"]
        assert all(e["attribution_status"] == "matched" for e in execs2)
        assert sum(Decimal(str(e["quantity"])) for e in execs2) == Decimal("368.8800")
        assert sum(Decimal(str(e["fee_usd"])) for e in execs2) == Decimal("0.92")

        j1 = state.get_trade_by_identifier(order_id="1736422")
        j2 = state.get_trade_by_identifier(order_id="1736454")
        assert j1 is not None and j2 is not None
        assert j1["status"] == "CANCELLED" and j2["status"] == "CANCELLED"
        assert j1["fully_executed_at"] is None and j2["fully_executed_at"] is None


def test_scanner_context_gate_draw_all_paths() -> None:
    now = datetime.now(timezone.utc)
    end_iso = (now + timedelta(days=5)).isoformat()

    markets = [
        # Enters need_detail (end_date missing), still incomplete after detail fetch
        {
            "condition_id": "draw-detail-incomplete",
            "question": "Will the match end in a draw?",
            "volume_total": "25000",
            "volume_24h": "5000",
            "live_price": {"buy": "0.30"},
            "active": True,
        },
        # Enters need_detail, enriched with clear event_title + rules
        {
            "condition_id": "draw-detail-complete",
            "question": "Will the match end in a draw?",
            "volume_total": "25000",
            "volume_24h": "5000",
            "live_price": {"buy": "0.28"},
            "active": True,
        },
        # Skips need_detail (end_date + clob_token_ids already populated), missing matchup/event
        {
            "condition_id": "draw-skip-incomplete",
            "question": "Will the match end in a draw?",
            "end_date": end_iso,
            "clob_token_ids": ["tok-inc-yes", "tok-inc-no"],
            "volume_total": "25000",
            "volume_24h": "5000",
            "live_price": {"buy": "0.31"},
            "active": True,
        },
        # Skips need_detail, has clear event context
        {
            "condition_id": "draw-skip-complete",
            "question": "Will the match end in a draw?",
            "event_title": "Real Madrid vs. Barcelona",
            "description": "Resolves Yes if Real Madrid vs. Barcelona ends in a draw after 90 minutes.",
            "end_date": end_iso,
            "clob_token_ids": ["tok-cmp-yes", "tok-cmp-no"],
            "volume_total": "25000",
            "volume_24h": "5000",
            "live_price": {"buy": "0.27"},
            "active": True,
        },
    ]

    detail_calls: list[str] = []

    def fake_get_market(cid: str) -> dict[str, Any]:
        detail_calls.append(cid)
        if cid == "draw-detail-incomplete":
            return {
                "condition_id": cid,
                "end_date": end_iso,
                "clob_token_ids": ["tok-det-inc-yes", "tok-det-inc-no"],
                "description": "Resolves Yes if the match ends in a draw.",
            }
        return {
            "condition_id": cid,
            "end_date": end_iso,
            "clob_token_ids": ["tok-det-cmp-yes", "tok-det-cmp-no"],
            "event_title": "Liverpool vs. Chelsea (Premier League)",
            "description": "Resolves Yes if Liverpool vs. Chelsea ends in a draw.",
        }

    def fake_books_batch(token_ids: list[str]) -> list[dict[str, Any]]:
        return [
            {
                "token_id": tid,
                "bids": [{"price": "0.28", "size": "500"}],
                "asks": [{"price": "0.30", "size": "500"}],
                "tick_size": "0.01",
                "min_order_size": "5",
            }
            for tid in token_ids
        ]

    fake_client = SimpleNamespace(
        list_events=lambda limit=80: [],
        list_active_markets=lambda limit=1000: markets,
        get_market=fake_get_market,
        get_books_batch=fake_books_batch,
        parse_book_metrics=PolySimWrapper.parse_book_metrics,
    )

    scanner = MarketScanner(fake_client, BotConfig(polysim_api_key="x", gemini_api_key="y"))  # type: ignore[arg-type]
    cands, _, _ = scanner.scan()
    by_id = {c.condition_id: c for c in cands}

    # Verify detail vs non-detail paths actually took their respective routes
    assert set(detail_calls) == {"draw-detail-incomplete", "draw-detail-complete"}
    assert "draw-skip-incomplete" not in detail_calls
    assert "draw-skip-complete" not in detail_calls

    assert by_id["draw-detail-incomplete"].context_status == "context_incomplete"
    assert by_id["draw-detail-incomplete"].context_reason
    assert by_id["draw-skip-incomplete"].context_status == "context_incomplete"
    assert by_id["draw-skip-incomplete"].context_reason

    assert by_id["draw-detail-complete"].context_status == "complete"
    assert by_id["draw-skip-complete"].context_status == "complete"


def test_immutable_versioned_forecast_and_separate_resolution(tmp_path: Any) -> None:
    db_path = tmp_path / "immutable_forecasts.db"
    step1_payload = {
        "dedup_key": "cycle-2026-12-01T16:00::mkt-chess::forecast",
        "ts": "2026-12-01T16:00:00+00:00",
        "market_id": "mkt-chess",
        "event_group_id": "eg-chess-5",
        "question": "Will Game 5 end in a draw?",
        "category": "culture",
        "end_date": "2026-12-10T18:00:00+00:00",
        "market_price": "0.5200",
        "market_price_observed_at": "2026-12-01T15:59:55+00:00",
        "context_status": "complete",
        "context_used": {
            "event_title": "FIDE World Chess Championship: Gukesh vs Ding",
            "rules": "Resolves Yes if Game 5 ends in a draw.",
            "news_articles": [{"title": "Game 5 preview", "published_at": "2026-12-01T14:00:00+00:00", "link": "https://example.test/1"}],
        },
        "model_version": "gemini-3.5-flash-lite",
        "prompt_version": "v2.0-dec2026",
        "code_version": "a96a281",
        "config_version": "cfg1234567890abcd",
        "p_blind": "0.6000",
        "p_blended": "0.5700",
        "confidence": "0.7500",
        "catalyst_freshness": "recent_24h",
        "edge_net": "0.0500",
        "strategy_type": "news_lag",
        "resolution_risk": "low",
        "reasoning": {"summary_de": "Ausgeglichene Eröffnungslage."},
        "forecast_only": True,
    }

    with StateStore(db_path) as state:
        fc_id_1, inserted_1 = state.record_immutable_forecast(step1_payload)
        assert inserted_1 is True
        assert fc_id_1 > 0

    # Reopen DB, repeat exact same processing step with mutated values -> ignored & original preserved
    with StateStore(db_path) as state:
        mutated_replay = dict(step1_payload, p_blind="0.9900", p_blended="0.9900", model_version="tampered-model")
        fc_id_replay, inserted_replay = state.record_immutable_forecast(mutated_replay)
        assert inserted_replay is False
        assert fc_id_replay == fc_id_1

        # Resolve market separately by forecast_id
        resolved_cnt = state.record_forecast_resolution(
            "mkt-chess",
            resolved_yes=True,
            resolved_at="2026-12-10T20:00:00+00:00",
        )
        assert resolved_cnt == 1

        # Deliberate later forecast gets its own distinct record
        fc_id_2, inserted_2 = state.record_immutable_forecast(
            dict(
                step1_payload,
                dedup_key="cycle-2026-12-02T16:00::mkt-chess::forecast",
                ts="2026-12-02T16:00:00+00:00",
                market_price="0.5400",
                market_price_observed_at="2026-12-02T15:59:58+00:00",
                p_blind="0.6200",
                p_blended="0.5900",
            )
        )
        assert inserted_2 is True
        assert fc_id_2 != fc_id_1

        records = state.get_forecast_records("mkt-chess")
        assert len(records) == 2
        orig = records[0]
        assert orig["id"] == fc_id_1
        assert orig["event_group_id"] == "eg-chess-5"
        assert orig["ts"] == "2026-12-01T16:00:00+00:00"
        assert orig["market_price"] == "0.5200"
        assert orig["market_price_observed_at"] == "2026-12-01T15:59:55+00:00"
        assert orig["model_version"] == "gemini-3.5-flash-lite"
        assert orig["prompt_version"] == "v2.0-dec2026"
        assert orig["code_version"] == "a96a281"
        assert orig["config_version"] == "cfg1234567890abcd"
        assert orig["p_blind"] == "0.6000"
        assert orig["p_blended"] == "0.5700"
        assert orig["context_used"]["event_title"] == "FIDE World Chess Championship: Gukesh vs Ding"

        res1 = state.get_forecast_resolution(fc_id_1)
        assert res1 is not None
        assert res1["resolved_outcome"] == "Yes"
        assert res1["brier_blended"] == "0.184900"
        assert res1["brier_blind"] == "0.160000"
        assert res1["brier_market"] == "0.230400"
        assert state.get_forecast_resolution(fc_id_2) is None


def test_run_cycle_forecast_only_zero_order_calls_under_circuit_breaker(tmp_path: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    import bot.orchestrator as orch

    db_path = tmp_path / "fo_cycle.db"
    dash_path = tmp_path / "dashboard_data.json"
    now = datetime.now(timezone.utc)
    end_iso = (now + timedelta(days=6)).isoformat()

    # Seed prior high equity snapshot to trigger 24h drawdown circuit breaker (12000 -> 10000 = -16.7%)
    with StateStore(db_path) as state:
        state.record_equity_snapshot(
            {
                "ts": (now - timedelta(hours=2)).isoformat(),
                "cash_usd": "12000.00",
                "positions_value_usd": "0.00",
                "equity_usd": "12000.00",
                "deployed_pct": "0.00",
                "unrealized_pnl_usd": "0.00",
                "realized_pnl_usd": "0.00",
                "open_positions_count": 0,
                "circuit_breaker_active": False,
            }
        )

    order_api_calls = {"buy": 0, "sell": 0, "cancel": 0, "history": 0}
    forecaster_questions: list[str] = []

    class FakeClient:
        def __init__(self, _cfg: Any) -> None:
            self.sdk = SimpleNamespace(list_wallets=lambda: [{"kind": "API", "baseline": "10000.00"}])

        def __enter__(self) -> "FakeClient":
            return self

        def __exit__(self, *_exc: object) -> None:
            return None

        def get_balance(self) -> dict[str, Any]:
            return {"balance": "8500.00", "total_value": "10000.00"}

        def get_portfolio(self) -> dict[str, Any]:
            return {"total_trades": 5}

        def get_positions(self, status: str = "OPEN") -> list[dict[str, Any]]:
            return [
                {
                    "market_id": "open-pos-mkt",
                    "question": "Will open position trigger exit?",
                    "category": "economics",
                    "outcome": "Yes",
                    "quantity": "100",
                    "avg_entry_price": "0.50",
                    "current_price": "0.55",
                    "current_value": "55.00",
                    "unrealized_pnl": "5.00",
                }
            ]

        def get_open_orders(self) -> list[dict[str, Any]]:
            return [
                {
                    "order_id": "stale-ord-1",
                    "market_id": "stale-ord-mkt",
                    "side": "BUY",
                    "quantity": "50",
                    "price": "0.40",
                    "created_at": (now - timedelta(hours=5)).isoformat(),
                }
            ]

        def get_settlements(self, limit: int = 100) -> list[dict[str, Any]]:
            return []

        def get_trade_history(self, limit: int = 100, offset: int = 0) -> list[dict[str, Any]]:
            order_api_calls["history"] += 1
            if offset > 0:
                return []
            return [
                {
                    "order_id": 7771,
                    "market_id": "open-pos-mkt",
                    "side": "BUY",
                    "outcome": "Yes",
                    "price": "0.5000",
                    "quantity": "100.0000",
                    "notional": "50.00",
                    "fee": "0.00",
                    "status": "FILLED",
                    "filled_at": "2026-12-01T10:00:00+00:00",
                    "created_at": "2026-12-01T10:00:00+00:00",
                }
            ]

        def get_order(self, order_id: Any) -> dict[str, Any]:
            return {"order_id": order_id, "status": "FILLED", "parent_order_id": None}

        def list_events(self, limit: int = 80) -> list[dict[str, Any]]:
            return []

        def list_active_markets(self, limit: int = 1000) -> list[dict[str, Any]]:
            return [
                {
                    "condition_id": "cand-draw-incomplete",
                    "question": "Will the match end in a draw?",
                    "end_date": end_iso,
                    "clob_token_ids": ["tok-bad-yes", "tok-bad-no"],
                    "volume_total": "40000",
                    "volume_24h": "9000",
                    "live_price": {"buy": "0.35"},
                    "active": True,
                },
                {
                    "condition_id": "cand-valid-fed",
                    "question": "Will the Fed cut rates at the December 2026 FOMC meeting?",
                    "category": "economics",
                    "event_group_id": "eg-fomc-dec",
                    "event_title": "December 2026 FOMC Rate Decision",
                    "description": "Resolves Yes if the FOMC cuts the target range at its December 2026 meeting.",
                    "end_date": end_iso,
                    "clob_token_ids": ["tok-fed-yes", "tok-fed-no"],
                    "volume_total": "50000",
                    "volume_24h": "8000",
                    "live_price": {"buy": "0.60"},
                    "active": True,
                },
            ]

        def get_market(self, market_id: str) -> dict[str, Any]:
            if market_id == "cand-valid-fed":
                return {
                    "condition_id": market_id,
                    "event_title": "December 2026 FOMC Rate Decision",
                    "description": "Resolves Yes if the FOMC cuts the target range at its December 2026 meeting.",
                }
            return {"condition_id": market_id, "resolved_outcome": ""}

        def get_books_batch(self, token_ids: list[str]) -> list[dict[str, Any]]:
            return [
                {
                    "token_id": tid,
                    "bids": [{"price": "0.59", "size": "400"}],
                    "asks": [{"price": "0.61", "size": "400"}],
                    "tick_size": "0.01",
                    "min_order_size": "5",
                }
                for tid in token_ids
            ]

        def get_orderbook(self, market_id: str, outcome: str = "Yes", depth: int = 10) -> dict[str, Any]:
            return {
                "bids": [{"price": "0.39", "size": "400"}],
                "asks": [{"price": "0.41", "size": "400"}],
                "tick_size": "0.01",
                "min_order_size": "5",
            }

        @staticmethod
        def parse_book_metrics(book: dict[str, Any]) -> dict[str, Decimal]:
            return PolySimWrapper.parse_book_metrics(book)

        def get_fee_rate_bps(self, _token_id: str) -> int:
            return 0

        def cancel_order(self, _order_id: str) -> dict[str, Any]:
            order_api_calls["cancel"] += 1
            return {"status": "CANCELLED"}

        def place_limit_order(self, **kwargs: Any) -> dict[str, Any]:
            side = str(kwargs.get("side") or "BUY").upper()
            order_api_calls["sell" if side == "SELL" else "buy"] += 1
            return {"status": "FILLED", "order_id": "should-never-happen"}

        def place_marketable_limit_order(self, **kwargs: Any) -> dict[str, Any]:
            side = str(kwargs.get("side") or "BUY").upper()
            order_api_calls["sell" if side == "SELL" else "buy"] += 1
            return {"status": "FILLED", "order_id": "should-never-happen"}

    class FakeForecaster:
        def __init__(self, cfg: Any) -> None:
            self.cfg = cfg

        def forecast(self, **kwargs: Any) -> Any:
            forecaster_questions.append(str(kwargs["question"]))
            return SimpleNamespace(
                p_blind=Decimal("0.7500"),
                p_blended=Decimal("0.7200"),
                confidence=Decimal("0.8000"),
                catalyst_freshness="recent_24h",
                resolution_risk="low",
                resolution_note="",
                base_rate=Decimal("0.6500"),
                bull_case="Bull",
                bear_case="Bear",
                summary_de="Gute makroökonomische Signale.",
                model_used=self.cfg.gemini_model,
                raw_reasoning={"summary_de": "Gute makroökonomische Signale."},
                api_attempts=1,
            )

    cfg = BotConfig(
        polysim_api_key="x",
        gemini_api_key="y",
        dry_run=False,
        forecast_only=True,
        db_path=db_path,
        dashboard_json_path=dash_path,
    )
    monkeypatch.setattr(orch.BotConfig, "from_env", classmethod(lambda cls, **_kw: cfg))
    monkeypatch.setattr(orch, "PolySimWrapper", FakeClient)
    monkeypatch.setattr(orch, "Superforecaster", FakeForecaster)
    monkeypatch.setattr(orch, "fetch_market_news", lambda *_a, **_kw: [])

    rc = orch.run_cycle(forecast_only_override=True, cycle_key="dec-fo-test-1")
    assert rc == 0

    # Zero order mutations (buy / sell / cancel strictly 0), read-only sync executed
    assert order_api_calls["buy"] == 0
    assert order_api_calls["sell"] == 0
    assert order_api_calls["cancel"] == 0
    assert order_api_calls["history"] >= 1

    # Context-incomplete market never reached the LLM; valid candidate did despite active circuit breaker
    assert forecaster_questions == ["Will the Fed cut rates at the December 2026 FOMC meeting?"]

    with StateStore(db_path) as state:
        records = state.get_forecast_records("cand-valid-fed")
        assert len(records) == 1
        rec = records[0]
        assert rec["forecast_only"] is True
        assert rec["event_group_id"] == "eg-fomc-dec"
        assert rec["p_blind"] == "0.7500"
        assert rec["p_blended"] == "0.7200"
        assert rec["model_version"] == "gemini-3.5-flash-lite"
        assert rec["prompt_version"]
        assert rec["code_version"]
        assert rec["config_version"] == cfg.config_version_hash()

        skips = state.get_candidate_evaluations(context_status="context_incomplete")
        assert len(skips) == 1
        assert skips[0]["market_id"] == "cand-draw-incomplete"
        assert skips[0]["outcome_action"] == "skipped_context_incomplete"

        assert len(state.get_trade_executions()) == 1


def test_fill_sync_pause_gap_recovery_across_restart(tmp_path: Any) -> None:
    def _make_fill(idx: int) -> dict[str, Any]:
        return {
            "order_id": idx,
            "market_id": f"mkt-{idx % 10}",
            "side": "BUY" if idx % 2 == 0 else "SELL",
            "outcome": "Yes",
            "price": "0.5000",
            "quantity": "10.0000",
            "notional": "5.00",
            "fee": "0.00",
            "status": "FILLED",
            "filled_at": f"2026-12-01T{idx // 3600:02d}:{(idx // 60) % 60:02d}:{idx % 60:02d}+00:00",
            "created_at": f"2026-12-01T{idx // 3600:02d}:{(idx // 60) % 60:02d}:{idx % 60:02d}+00:00",
        }

    # Initial 10 fills (ids 1..10, newest first)
    feed: dict[str, list[dict[str, Any]]] = {
        "rows": [_make_fill(i) for i in range(10, 0, -1)]
    }
    fake_client = SimpleNamespace(
        get_trade_history=lambda *, limit=100, offset=0: feed["rows"][offset : offset + limit],
        get_order=lambda oid: {"order_id": oid, "parent_order_id": None, "status": "FILLED"},
    )
    cfg = BotConfig(polysim_api_key="x", gemini_api_key="y", dry_run=True)
    db_path = tmp_path / "pause_gap.db"

    # Run 1: initial 10 fills imported, backfill_complete=1
    with StateStore(db_path) as state:
        engine = ExecutionEngine(fake_client, state, cfg)  # type: ignore[arg-type]
        r1 = engine.sync_api_fills()
        assert r1["new_executions"] == 10
        assert r1["backfill_complete"] == 1
        assert state.conn.execute("SELECT COUNT(*) FROM trade_executions").fetchone()[0] == 10

    # Long pause: 500 new fills arrive (ids 1001..1500 newest-first + older 10..1 = 510 total)
    feed["rows"] = [_make_fill(i) for i in range(1500, 1000, -1)] + feed["rows"]

    # Run 2: page budget stops at 420 new fills -> 430 total, detects gap so backfill_complete=0
    with StateStore(db_path) as state:
        engine = ExecutionEngine(fake_client, state, cfg)  # type: ignore[arg-type]
        r2 = engine.sync_api_fills()
        assert r2["new_executions"] == 420
        assert r2["backfill_complete"] == 0
        assert state.conn.execute("SELECT COUNT(*) FROM trade_executions").fetchone()[0] == 430

    # Reopen DB after restart -> Run 3 resumes the 80-fill gap and reaches all 510 unique executions
    with StateStore(db_path) as state:
        engine = ExecutionEngine(fake_client, state, cfg)  # type: ignore[arg-type]
        r3 = engine.sync_api_fills()
        assert r3["new_executions"] == 80
        assert r3["backfill_complete"] == 1
        assert state.conn.execute("SELECT COUNT(*) FROM trade_executions").fetchone()[0] == 510

        # Run 4: fully caught up -> adds 0
        r4 = engine.sync_api_fills()
        assert r4["new_executions"] == 0
        assert r4["backfill_complete"] == 1
        assert state.conn.execute("SELECT COUNT(*) FROM trade_executions").fetchone()[0] == 510


def _make_cycle_test_client(
    *,
    active_markets: list[dict[str, Any]],
    market_details: dict[str, dict[str, Any]] | None = None,
    order_calls: dict[str, int] | None = None,
    with_open_position_and_stale_order: bool = False,
) -> type:
    now = datetime.now(timezone.utc)
    calls = order_calls if order_calls is not None else {"buy": 0, "sell": 0, "cancel": 0}
    details = market_details or {}

    class _CycleStubClient:
        def __init__(self, _cfg: Any) -> None:
            self.sdk = SimpleNamespace(list_wallets=lambda: [{"kind": "API", "baseline": "10000.00"}])

        def __enter__(self) -> "_CycleStubClient":
            return self

        def __exit__(self, *_exc: object) -> None:
            return None

        def get_balance(self) -> dict[str, Any]:
            return {"balance": "9000.00", "total_value": "10000.00"}

        def get_portfolio(self) -> dict[str, Any]:
            return {"total_trades": 1}

        def get_positions(self, status: str = "OPEN") -> list[dict[str, Any]]:
            if not with_open_position_and_stale_order:
                return []
            return [
                {
                    "market_id": "open-pos-mkt",
                    "question": "Will open position exit?",
                    "category": "economics",
                    "outcome": "Yes",
                    "quantity": "100",
                    "avg_entry_price": "0.50",
                    "current_price": "0.55",
                    "current_value": "55.00",
                    "unrealized_pnl": "5.00",
                }
            ]

        def get_open_orders(self) -> list[dict[str, Any]]:
            if not with_open_position_and_stale_order:
                return []
            return [
                {
                    "order_id": "stale-ord-1",
                    "market_id": "stale-ord-mkt",
                    "side": "BUY",
                    "quantity": "50",
                    "price": "0.40",
                    "created_at": (now - timedelta(hours=5)).isoformat(),
                }
            ]

        def get_settlements(self, limit: int = 100) -> list[dict[str, Any]]:
            return []

        def get_trade_history(self, limit: int = 100, offset: int = 0) -> list[dict[str, Any]]:
            return []

        def get_order(self, order_id: Any) -> dict[str, Any]:
            return {"order_id": order_id, "status": "FILLED", "parent_order_id": None}

        def list_events(self, limit: int = 80) -> list[dict[str, Any]]:
            return []

        def list_active_markets(self, limit: int = 1000) -> list[dict[str, Any]]:
            return list(active_markets)

        def get_market(self, market_id: str) -> dict[str, Any]:
            return dict(details.get(market_id, {"condition_id": market_id, "resolved_outcome": ""}))

        def get_books_batch(self, token_ids: list[str]) -> list[dict[str, Any]]:
            return [
                {
                    "token_id": tid,
                    "bids": [{"price": "0.55", "size": "400"}],
                    "asks": [{"price": "0.57", "size": "400"}],
                    "tick_size": "0.01",
                    "min_order_size": "5",
                }
                for tid in token_ids
            ]

        def get_orderbook(self, market_id: str, outcome: str = "Yes", depth: int = 10) -> dict[str, Any]:
            return {
                "bids": [{"price": "0.42", "size": "400"}],
                "asks": [{"price": "0.44", "size": "400"}],
                "tick_size": "0.01",
                "min_order_size": "5",
            }

        @staticmethod
        def parse_book_metrics(book: dict[str, Any]) -> dict[str, Decimal]:
            return PolySimWrapper.parse_book_metrics(book)

        def get_fee_rate_bps(self, _token_id: str) -> int:
            return 0

        def cancel_order(self, _order_id: str) -> dict[str, Any]:
            calls["cancel"] += 1
            return {"status": "CANCELLED"}

        def place_limit_order(self, **kwargs: Any) -> dict[str, Any]:
            side = str(kwargs.get("side") or "BUY").upper()
            calls["sell" if side == "SELL" else "buy"] += 1
            return {"status": "FILLED", "order_id": "never"}

        def place_marketable_limit_order(self, **kwargs: Any) -> dict[str, Any]:
            side = str(kwargs.get("side") or "BUY").upper()
            calls["sell" if side == "SELL" else "buy"] += 1
            return {"status": "FILLED", "order_id": "never"}

    return _CycleStubClient


def test_workflow_starts_forecast_only_and_blocks_orders_even_when_dry_run_false(
    tmp_path: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import re
    import shlex
    from pathlib import Path
    import bot.orchestrator as orch

    wf_path = Path(__file__).resolve().parent.parent / ".github" / "workflows" / "trade.yml"
    wf_text = wf_path.read_text(encoding="utf-8")
    assert "--forecast-only" in wf_text
    assert 'FORECAST_ONLY: "true"' in wf_text or "FORECAST_ONLY: 'true'" in wf_text

    m_run = re.search(r"run:\s*(python\s+-m\s+bot\.orchestrator[^\r\n]*)", wf_text)
    assert m_run is not None
    cmd_parts = shlex.split(m_run.group(1))
    assert cmd_parts[:3] == ["python", "-m", "bot.orchestrator"]
    cli_args = cmd_parts[3:]
    assert "--forecast-only" in cli_args

    db_path = tmp_path / "wf_cycle.db"
    dash_path = tmp_path / "wf_dash.json"
    end_iso = (datetime.now(timezone.utc) + timedelta(days=5)).isoformat()
    order_calls = {"buy": 0, "sell": 0, "cancel": 0}

    StubClient = _make_cycle_test_client(
        active_markets=[
            {
                "condition_id": "mkt-wf-1",
                "question": "Will Germany win the 2026 UEFA Nations League group?",
                "category": "sports",
                "event_group_id": "eg-wf-1",
                "event_title": "UEFA Nations League 2026",
                "description": "Resolves Yes if Germany finishes first in its group.",
                "end_date": end_iso,
                "clob_token_ids": ["tok-wf-yes", "tok-wf-no"],
                "volume_total": "40000",
                "volume_24h": "7000",
                "live_price": {"buy": "0.56"},
                "active": True,
            }
        ],
        order_calls=order_calls,
        with_open_position_and_stale_order=True,
    )

    class StubForecaster:
        def __init__(self, cfg: Any) -> None:
            self.cfg = cfg

        def forecast(self, **_kwargs: Any) -> Any:
            return SimpleNamespace(
                p_blind=Decimal("0.7500"),
                p_blended=Decimal("0.7000"),
                confidence=Decimal("0.8000"),
                catalyst_freshness="recent_24h",
                resolution_risk="low",
                resolution_note="",
                base_rate=Decimal("0.6000"),
                bull_case="Strong squad",
                bear_case="Tough away match",
                summary_de="Deutschland hat eine solide Ausgangslage.",
                model_used=self.cfg.gemini_model,
                raw_reasoning={"summary_de": "Deutschland hat eine solide Ausgangslage."},
                api_attempts=1,
                prompt_text="stubbed prompt",
            )

    # Deliberately set DRY_RUN=false and NO FORECAST_ONLY env var -> workflow CLI flag must block orders
    monkeypatch.setenv("POLYSIM_API_KEY", "x")
    monkeypatch.setenv("GEMINI_API_KEY", "y")
    monkeypatch.setenv("DRY_RUN", "false")
    monkeypatch.delenv("FORECAST_ONLY", raising=False)
    monkeypatch.setenv("GITHUB_RUN_ID", "998877")

    orig_from_env = BotConfig.from_env

    def _patched_from_env(cls: Any, dry_run_override: bool | None = None, forecast_only_override: bool | None = None) -> BotConfig:
        base = orig_from_env(dry_run_override=dry_run_override, forecast_only_override=forecast_only_override)
        return BotConfig(
            polysim_api_key=base.polysim_api_key,
            gemini_api_key=base.gemini_api_key,
            polysim_base_url=base.polysim_base_url,
            gemini_model=base.gemini_model,
            dry_run=base.dry_run,
            forecast_only=base.forecast_only,
            db_path=db_path,
            dashboard_json_path=dash_path,
        )

    monkeypatch.setattr(orch.BotConfig, "from_env", classmethod(_patched_from_env))
    monkeypatch.setattr(orch, "PolySimWrapper", StubClient)
    monkeypatch.setattr(orch, "Superforecaster", StubForecaster)
    monkeypatch.setattr(orch, "fetch_market_news", lambda *_a, **_kw: [])

    rc = orch.main(cli_args)
    assert rc == 0
    assert order_calls == {"buy": 0, "sell": 0, "cancel": 0}

    with StateStore(db_path) as state:
        recs = state.get_forecast_records("mkt-wf-1")
        assert len(recs) == 1
        assert recs[0]["forecast_only"] is True


def test_saved_context_matches_exact_prompt_sent_to_model(
    tmp_path: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import json
    import bot.forecaster as fc_mod
    import bot.orchestrator as orch

    captured_prompts: list[str] = []

    class FakeGenaiClient:
        def __init__(self, **_kwargs: Any) -> None:
            self.models = SimpleNamespace(generate_content=self._generate_content)

        def _generate_content(self, *, model: str, contents: str, config: Any) -> Any:
            captured_prompts.append(contents)
            return SimpleNamespace(
                text=json.dumps(
                    {
                        "resolution_trap_risk": "low",
                        "resolution_note": "Clear rules",
                        "base_rate": 0.55,
                        "bull_case": "Hawkish surprise",
                        "bear_case": "Dovish guidance",
                        "catalyst_freshness": "breaking_lt_6h",
                        "p_blind": 0.52,
                        "confidence": 0.65,
                        "summary_de": "Widerspruechliche Meldungen im Vorfeld.",
                    }
                )
            )

    monkeypatch.setattr(fc_mod.genai, "Client", FakeGenaiClient)

    db_path = tmp_path / "prompt_capture.db"
    dash_path = tmp_path / "prompt_dash.json"
    end_iso = (datetime.now(timezone.utc) + timedelta(days=5)).isoformat()
    order_calls = {"buy": 0, "sell": 0, "cancel": 0}

    StubClient = _make_cycle_test_client(
        active_markets=[
            {
                "condition_id": "mkt-prompt-1",
                "question": "Will the ECB cut rates in December 2026?",
                "category": "economics",
                "event_group_id": "eg-ecb-dec",
                "event_title": "December 2026 ECB Rate Decision",
                "description": "Resolves Yes if the ECB cuts its deposit rate at the Dec 2026 meeting.",
                "end_date": end_iso,
                "clob_token_ids": ["tok-ecb-yes", "tok-ecb-no"],
                "volume_total": "45000",
                "volume_24h": "8000",
                "live_price": {"buy": "0.56"},
                "active": True,
            }
        ],
        market_details={
            "mkt-prompt-1": {
                "condition_id": "mkt-prompt-1",
                "event_title": "December 2026 ECB Rate Decision",
                "description": "Resolves Yes if the ECB cuts its deposit rate at the Dec 2026 meeting.",
            }
        },
        order_calls=order_calls,
    )

    contradictory_news = [
        {
            "title": "Central bank policy note",
            "source": "WireA",
            "snippet": "Officials warn inflation persistence may delay any rate cut until 2027.",
            "age_hours": 1.5,
            "published_at": "2026-12-01T14:00:00+00:00",
            "link": "https://wire-a.example/1",
        },
        {
            "title": "Central bank policy note",
            "source": "WireB",
            "snippet": "Sources report majority backing for an immediate 25bp rate cut this week.",
            "age_hours": 3.0,
            "published_at": "2026-12-01T12:30:00+00:00",
            "link": "https://wire-b.example/2",
        },
    ]

    cfg = BotConfig(
        polysim_api_key="x",
        gemini_api_key="y",
        dry_run=False,
        forecast_only=True,
        db_path=db_path,
        dashboard_json_path=dash_path,
    )
    monkeypatch.setattr(orch.BotConfig, "from_env", classmethod(lambda cls, **_kw: cfg))
    monkeypatch.setattr(orch, "PolySimWrapper", StubClient)
    monkeypatch.setattr(orch, "fetch_market_news", lambda *_a, **_kw: list(contradictory_news))

    rc = orch.run_cycle(forecast_only_override=True, cycle_key="prompt-sync-1")
    assert rc == 0
    assert order_calls == {"buy": 0, "sell": 0, "cancel": 0}
    assert len(captured_prompts) == 1

    with StateStore(db_path) as state:
        recs = state.get_forecast_records("mkt-prompt-1")
        assert len(recs) == 1
        ctx = recs[0]["context_used"]
        assert ctx["prompt_text"] == captured_prompts[0]
        assert "Officials warn inflation persistence may delay any rate cut until 2027." in ctx["prompt_text"]
        assert "Sources report majority backing for an immediate 25bp rate cut this week." in ctx["prompt_text"]
        assert len(ctx["news_articles"]) == 2
        assert ctx["news_articles"][0]["snippet"] != ctx["news_articles"][1]["snippet"]


def test_context_gate_rejects_date_only_rule_for_draw_question() -> None:
    from bot.scanner import evaluate_market_context

    # Direct check: date-only rule does NOT identify the matchup
    status_bad, reason_bad = evaluate_market_context(
        "Will the match end in a draw?",
        event_title="",
        rules="The match ends on December 1, 2026.",
    )
    assert status_bad == "context_incomplete"
    assert reason_bad

    # Counter-check: same question & rule WITH explicit participants in event_title passes
    status_ok, reason_ok = evaluate_market_context(
        "Will the match end in a draw?",
        event_title="Arsenal vs. Chelsea",
        rules="The match ends on December 1, 2026.",
    )
    assert status_ok == "complete"
    assert reason_ok == ""

    # Also verify end-to-end through MarketScanner.scan()
    now = datetime.now(timezone.utc)
    end_iso = (now + timedelta(days=4)).isoformat()
    markets = [
        {
            "condition_id": "draw-date-only",
            "question": "Will the match end in a draw?",
            "event_title": "",
            "description": "The match ends on December 1, 2026.",
            "end_date": end_iso,
            "clob_token_ids": ["tok-do-y", "tok-do-n"],
            "volume_total": "25000",
            "volume_24h": "5000",
            "live_price": {"buy": "0.30"},
            "active": True,
        },
        {
            "condition_id": "draw-with-teams",
            "question": "Will the match end in a draw?",
            "event_title": "Arsenal vs. Chelsea",
            "description": "The match ends on December 1, 2026.",
            "end_date": end_iso,
            "clob_token_ids": ["tok-wt-y", "tok-wt-n"],
            "volume_total": "25000",
            "volume_24h": "5000",
            "live_price": {"buy": "0.30"},
            "active": True,
        },
    ]
    fake_client = SimpleNamespace(
        list_events=lambda limit=80: [],
        list_active_markets=lambda limit=1000: markets,
        get_market=lambda cid: {"condition_id": cid},
        get_books_batch=lambda tids: [
            {
                "token_id": tid,
                "bids": [{"price": "0.29", "size": "500"}],
                "asks": [{"price": "0.31", "size": "500"}],
                "tick_size": "0.01",
                "min_order_size": "5",
            }
            for tid in tids
        ],
        parse_book_metrics=PolySimWrapper.parse_book_metrics,
    )
    scanner = MarketScanner(fake_client, BotConfig(polysim_api_key="x", gemini_api_key="y"))  # type: ignore[arg-type]
    cands, _, _ = scanner.scan()
    by_id = {c.condition_id: c for c in cands}
    assert by_id["draw-date-only"].context_status == "context_incomplete"
    assert by_id["draw-with-teams"].context_status == "complete"


def test_repeated_actions_run_is_idempotent_while_new_run_creates_new_record(
    tmp_path: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import bot.orchestrator as orch

    db_path = tmp_path / "gha_repeat.db"
    dash_path = tmp_path / "gha_dash.json"
    end_iso = (datetime.now(timezone.utc) + timedelta(days=5)).isoformat()
    llm_calls = {"count": 0}

    StubClient = _make_cycle_test_client(
        active_markets=[
            {
                "condition_id": "mkt-gha-1",
                "question": "Will inflation in Eurozone exceed 2.5% in December 2026?",
                "category": "economics",
                "event_group_id": "eg-ez-cpi",
                "event_title": "Eurozone December 2026 HICP",
                "description": "Resolves Yes if Eurostat December 2026 YoY HICP > 2.5%.",
                "end_date": end_iso,
                "clob_token_ids": ["tok-ez-yes", "tok-ez-no"],
                "volume_total": "40000",
                "volume_24h": "7000",
                "live_price": {"buy": "0.45"},
                "active": True,
            },
            {
                "condition_id": "mkt-gha-skip",
                "question": "Will the match end in a draw?",
                "event_title": "",
                "description": "The match ends on December 1, 2026.",
                "end_date": end_iso,
                "clob_token_ids": ["tok-sk-yes", "tok-sk-no"],
                "volume_total": "30000",
                "volume_24h": "6000",
                "live_price": {"buy": "0.30"},
                "active": True,
            },
        ]
    )

    class StubForecaster:
        def __init__(self, cfg: Any) -> None:
            self.cfg = cfg

        def forecast(self, **_kwargs: Any) -> Any:
            llm_calls["count"] += 1
            return SimpleNamespace(
                p_blind=Decimal("0.5500"),
                p_blended=Decimal("0.5100"),
                confidence=Decimal("0.7000"),
                catalyst_freshness="recent_24h",
                resolution_risk="low",
                resolution_note="",
                base_rate=Decimal("0.5000"),
                bull_case="Energy base effects",
                bear_case="Weak demand",
                summary_de="Inflation duerfte leicht ueber 2,5 % liegen.",
                model_used=self.cfg.gemini_model,
                raw_reasoning={"run_call": llm_calls["count"]},
                api_attempts=1,
                prompt_text=f"prompt-call-{llm_calls['count']}",
            )

    news_feed = {
        "items": [
            {
                "title": "Flash estimate preview",
                "source": "Wire1",
                "snippet": "Initial survey sees 2.6% YoY.",
                "age_hours": 2.0,
                "published_at": "2026-12-01T12:00:00+00:00",
                "link": "https://news.example/1",
            }
        ]
    }
    cfg = BotConfig(
        polysim_api_key="x",
        gemini_api_key="y",
        dry_run=False,
        forecast_only=True,
        db_path=db_path,
        dashboard_json_path=dash_path,
    )
    monkeypatch.setattr(orch.BotConfig, "from_env", classmethod(lambda cls, **_kw: cfg))
    monkeypatch.setattr(orch, "PolySimWrapper", StubClient)
    monkeypatch.setattr(orch, "Superforecaster", StubForecaster)
    monkeypatch.setattr(orch, "fetch_market_news", lambda *_a, **_kw: list(news_feed["items"]))

    # Run 1 + Run 2 share the same GITHUB_RUN_ID (even if an unseen headline appears) -> strictly idempotent
    monkeypatch.setenv("GITHUB_RUN_ID", "2026120101")
    monkeypatch.delenv("CYCLE_KEY", raising=False)
    assert orch.run_cycle(forecast_only_override=True) == 0

    news_feed["items"].append(
        {
            "title": "Second flash headline",
            "source": "Wire2",
            "snippet": "Revised consensus at 2.65% YoY.",
            "age_hours": 0.5,
            "published_at": "2026-12-01T15:30:00+00:00",
            "link": "https://news.example/2",
        }
    )
    assert orch.run_cycle(forecast_only_override=True) == 0

    with StateStore(db_path) as state:
        assert llm_calls["count"] == 1
        assert len(state.get_forecast_records("mkt-gha-1")) == 1
        assert state.count_forecasts_total() == 1
        evals = state.get_candidate_evaluations()
        assert len(evals) == 2
        assert len([e for e in evals if e["outcome_action"] == "forecasted"]) == 1
        assert len([e for e in evals if e["outcome_action"] == "skipped_context_incomplete"]) == 1

    # Run 3 is a genuinely new regular Actions run with new news -> creates a distinct 2nd record
    monkeypatch.setenv("GITHUB_RUN_ID", "2026120102")
    assert orch.run_cycle(forecast_only_override=True) == 0

    with StateStore(db_path) as state:
        assert llm_calls["count"] == 2
        recs = state.get_forecast_records("mkt-gha-1")
        assert len(recs) == 2
        assert recs[0]["dedup_key"] != recs[1]["dedup_key"]
        assert state.count_forecasts_total() == 2
        evals = state.get_candidate_evaluations()
        assert len([e for e in evals if e["outcome_action"] == "forecasted"]) == 2
        assert len([e for e in evals if e["outcome_action"] == "skipped_context_incomplete"]) == 2


def test_coverage_denominator_records_all_30_candidates_and_is_idempotent(
    tmp_path: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import bot.orchestrator as orch

    db_path = tmp_path / "cov_30.db"
    dash_path = tmp_path / "cov_30_dash.json"
    now = datetime.now(timezone.utc)
    end_iso = (now + timedelta(days=5)).isoformat()

    # Seed 1 market on 6h cooldown (already forecasted 1h ago)
    with StateStore(db_path) as state:
        state.record_forecast(
            {
                "ts": (now - timedelta(hours=1)).isoformat(),
                "market_id": "mkt-cov-cooldown",
                "question": "Will UK inflation fall below 2%?",
                "category": "economics",
                "end_date": end_iso,
                "market_price": "0.5500",
                "p_blind": "0.5500",
                "p_blended": "0.5500",
                "confidence": "0.7000",
                "catalyst_freshness": "recent_24h",
                "edge_net": "0.0000",
                "strategy_type": "news_lag",
                "resolution_risk": "low",
                "reasoning": {},
            }
        )

    # Build 30 distinct scanner candidates covering all decision classes:
    # rank 1: context_incomplete
    # rank 2: model_error (forecaster raises)
    # rank 3: cooldown (recent forecast + 0 news)
    # ranks 4..25: valid complete candidates (max_forecasts_per_run=3 -> 3 forecasted + 19 skipped_budget)
    # ranks 26..30: beyond top 25 -> 5 skipped_rank_cutoff
    markets: list[dict[str, Any]] = []
    details: dict[str, dict[str, Any]] = {}
    for i in range(1, 31):
        vol24 = str(50000 - i * 100)
        if i == 1:
            cid = "mkt-cov-incomplete"
            q = "Will the match end in a draw?"
            ev_title = ""
            desc = "The match ends on December 1, 2026."
        elif i == 2:
            cid = "mkt-cov-error"
            q = "Will candidate error market trigger model failure?"
            ev_title = "Model Error Fixture Event"
            desc = "Resolves Yes if error triggers."
        elif i == 3:
            cid = "mkt-cov-cooldown"
            q = "Will UK inflation fall below 2%?"
            ev_title = "UK CPI December 2026"
            desc = "Resolves Yes if UK CPI < 2%."
        else:
            cid = f"mkt-cov-{i:02d}"
            q = f"Will macro indicator {i:02d} exceed target in Q4 2026?"
            ev_title = f"Macro Release {i:02d} 2026"
            desc = f"Resolves Yes if macro indicator {i:02d} > target."

        markets.append(
            {
                "condition_id": cid,
                "question": q,
                "category": "economics",
                "event_group_id": f"eg-{cid}",
                "event_title": ev_title,
                "description": desc,
                "end_date": end_iso,
                "clob_token_ids": [f"tok-{cid}-y", f"tok-{cid}-n"],
                "volume_total": "40000",
                "volume_24h": vol24,
                "live_price": {"buy": "0.56"},
                "active": True,
            }
        )
        details[cid] = {"condition_id": cid, "event_title": ev_title, "description": desc}

    StubClient = _make_cycle_test_client(active_markets=markets, market_details=details)
    llm_calls = {"count": 0}

    class StubForecaster:
        def __init__(self, cfg: Any) -> None:
            self.cfg = cfg

        def forecast(self, **kwargs: Any) -> Any:
            if "error market" in str(kwargs.get("question") or "").lower():
                err = RuntimeError("simulated gemini timeout")
                err.api_attempts = 1  # type: ignore[attr-defined]
                raise err
            llm_calls["count"] += 1
            return SimpleNamespace(
                p_blind=Decimal("0.7000"),
                p_blended=Decimal("0.6500"),
                confidence=Decimal("0.7500"),
                catalyst_freshness="recent_24h",
                resolution_risk="low",
                resolution_note="",
                base_rate=Decimal("0.6000"),
                bull_case="Bull",
                bear_case="Bear",
                summary_de="Prognose erstellt.",
                model_used=self.cfg.gemini_model,
                raw_reasoning={"q": kwargs["question"]},
                api_attempts=1,
                prompt_text="prompt",
            )

    # Model budget = 4 (1 consumed by api_attempts on error market -> 3 successful forecasts, rest skipped_budget)
    cfg = BotConfig(
        polysim_api_key="x",
        gemini_api_key="y",
        dry_run=False,
        forecast_only=True,
        max_forecasts_per_run=4,
        db_path=db_path,
        dashboard_json_path=dash_path,
    )
    monkeypatch.setattr(orch.BotConfig, "from_env", classmethod(lambda cls, **_kw: cfg))
    monkeypatch.setattr(orch, "PolySimWrapper", StubClient)
    monkeypatch.setattr(orch, "Superforecaster", StubForecaster)
    monkeypatch.setattr(orch, "fetch_market_news", lambda *_a, **_kw: [])
    monkeypatch.setenv("GITHUB_RUN_ID", "cov-run-30")
    monkeypatch.delenv("CYCLE_KEY", raising=False)

    assert orch.run_cycle(forecast_only_override=True) == 0
    # Repeat exact same run ID -> strictly idempotent (0 additional LLM calls, still 30 decisions)
    assert orch.run_cycle(forecast_only_override=True) == 0

    assert llm_calls["count"] == 3
    with StateStore(db_path) as state:
        evals = state.get_candidate_evaluations(cycle_key="gha-cov-run-30")
        assert len(evals) == 30
        assert len({e["market_id"] for e in evals}) == 30

        by_action: dict[str, list[dict[str, Any]]] = {}
        for e in evals:
            by_action.setdefault(e["outcome_action"], []).append(e)

        assert len(by_action["skipped_context_incomplete"]) == 1
        assert len(by_action["skipped_model_error"]) == 1
        assert len(by_action["skipped_cooldown"]) == 1
        assert len(by_action["forecasted"]) == 3
        assert len(by_action["skipped_budget"]) == 19
        assert len(by_action["skipped_rank_cutoff"]) == 5

        recs_by_id = {r["id"]: r for r in state.get_forecast_records()}
        assert len(recs_by_id) == 3
        for e in by_action["forecasted"]:
            assert e["forecast_record_id"] is not None
            linked = recs_by_id[int(e["forecast_record_id"])]
            assert linked["market_id"] == e["market_id"]

        # Legacy table also only contains the 1 seeded cooldown row + 3 new forecasts
        assert state.count_forecasts_total() == 4


def test_atomic_forecast_bundle_crash_rollback_and_partial_link_repair(
    tmp_path: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import bot.orchestrator as orch

    # Part A: simulated crash between writes inside record_forecast_bundle rolls back cleanly
    atomic_db = tmp_path / "atomic_crash.db"

    def _boom() -> None:
        raise RuntimeError("simulated power loss between writes")

    with StateStore(atomic_db) as state:
        with pytest.raises(RuntimeError, match="simulated power loss"):
            state.record_forecast_bundle(
                immutable_data={
                    "dedup_key": "dk-fc-1",
                    "ts": "2026-12-01T16:40:00+00:00",
                    "market_id": "mkt-atom-1",
                    "event_group_id": "eg-atom",
                    "question": "Will atomic test pass?",
                    "category": "tech",
                    "end_date": "2026-12-10T00:00:00+00:00",
                    "market_price": "0.5000",
                    "market_price_observed_at": "2026-12-01T16:39:59+00:00",
                    "context_status": "complete",
                    "context_used": {"event_title": "Atomic Test", "rules": "Rules"},
                    "model_version": "gemini-3.5-flash-lite",
                    "prompt_version": "v2.0-dec2026",
                    "code_version": "a96a281",
                    "config_version": "cfg123",
                    "p_blind": "0.7000",
                    "p_blended": "0.6600",
                    "forecast_only": True,
                },
                legacy_data={
                    "ts": "2026-12-01T16:40:00+00:00",
                    "market_id": "mkt-atom-1",
                    "question": "Will atomic test pass?",
                    "category": "tech",
                    "end_date": "2026-12-10T00:00:00+00:00",
                    "market_price": "0.5000",
                    "p_blind": "0.7000",
                    "p_blended": "0.6600",
                    "confidence": "0.8000",
                    "catalyst_freshness": "recent_24h",
                    "edge_net": "0.1600",
                    "strategy_type": "news_lag",
                    "resolution_risk": "low",
                    "reasoning": {},
                },
                evaluation_data={
                    "dedup_key": "dk-eval-1",
                    "cycle_key": "atom-1",
                    "scanner_rank": 1,
                    "ts": "2026-12-01T16:40:00+00:00",
                    "market_id": "mkt-atom-1",
                    "event_group_id": "eg-atom",
                    "question": "Will atomic test pass?",
                    "context_status": "complete",
                },
                after_immutable_hook=_boom,
            )

    with StateStore(atomic_db) as state:
        assert state.get_forecast_records() == []
        assert state.count_forecasts_total() == 0
        assert state.get_candidate_evaluations() == []

    # Part B: torn state where an orphaned forecast_records row exists without legacy or evaluation rows
    torn_db = tmp_path / "torn_recovery.db"
    torn_dash = tmp_path / "torn_dash.json"
    end_iso = (datetime.now(timezone.utc) + timedelta(days=5)).isoformat()
    cycle_key = "gha-torn-run-1"
    from bot.state import hash_text

    with StateStore(torn_db) as state:
        orphan_id, inserted = state.record_immutable_forecast(
            {
                "dedup_key": hash_text(f"{cycle_key}::mkt-torn-1::forecast"),
                "ts": "2026-12-01T16:41:00+00:00",
                "market_id": "mkt-torn-1",
                "event_group_id": "eg-torn",
                "question": "Will torn recovery link legacy and evaluation?",
                "category": "economics",
                "end_date": end_iso,
                "market_price": "0.5600",
                "market_price_observed_at": "2026-12-01T16:40:59+00:00",
                "context_status": "complete",
                "context_used": {"event_title": "Torn Event", "rules": "Resolves Yes on completion."},
                "model_version": "gemini-3.5-flash-lite",
                "prompt_version": "v2.0-dec2026",
                "code_version": "a96a281",
                "config_version": "cfg123",
                "p_blind": "0.7200",
                "p_blended": "0.6800",
                "confidence": "0.7500",
                "catalyst_freshness": "recent_24h",
                "edge_net": "0.1200",
                "strategy_type": "news_lag",
                "resolution_risk": "low",
                "reasoning": {"summary_de": "Wiederanlauf-Test."},
                "forecast_only": True,
            }
        )
        assert inserted is True
        assert state.count_forecasts_total() == 0
        assert state.get_candidate_evaluations() == []

    StubClient = _make_cycle_test_client(
        active_markets=[
            {
                "condition_id": "mkt-torn-1",
                "question": "Will torn recovery link legacy and evaluation?",
                "category": "economics",
                "event_group_id": "eg-torn",
                "event_title": "Torn Event",
                "description": "Resolves Yes on completion.",
                "end_date": end_iso,
                "clob_token_ids": ["tok-t1-y", "tok-t1-n"],
                "volume_total": "40000",
                "volume_24h": "7000",
                "live_price": {"buy": "0.56"},
                "active": True,
            }
        ]
    )
    llm_calls = {"count": 0}

    class NeverCalledForecaster:
        def __init__(self, _cfg: Any) -> None:
            pass

        def forecast(self, **_kwargs: Any) -> Any:
            llm_calls["count"] += 1
            raise AssertionError("Should repair links without re-invoking LLM for same run ID")

    cfg = BotConfig(
        polysim_api_key="x",
        gemini_api_key="y",
        dry_run=False,
        forecast_only=True,
        db_path=torn_db,
        dashboard_json_path=torn_dash,
    )
    monkeypatch.setattr(orch.BotConfig, "from_env", classmethod(lambda cls, **_kw: cfg))
    monkeypatch.setattr(orch, "PolySimWrapper", StubClient)
    monkeypatch.setattr(orch, "Superforecaster", NeverCalledForecaster)
    monkeypatch.setattr(orch, "fetch_market_news", lambda *_a, **_kw: [])
    monkeypatch.setenv("GITHUB_RUN_ID", "torn-run-1")
    monkeypatch.delenv("CYCLE_KEY", raising=False)

    assert orch.run_cycle(forecast_only_override=True) == 0
    assert llm_calls["count"] == 0

    with StateStore(torn_db) as state:
        recs = state.get_forecast_records("mkt-torn-1")
        assert len(recs) == 1
        assert recs[0]["id"] == orphan_id
        assert state.count_forecasts_total() == 1
        evals = state.get_candidate_evaluations(cycle_key=cycle_key)
        assert len(evals) == 1
        assert evals[0]["outcome_action"] == "forecasted"
        assert evals[0]["forecast_record_id"] == orphan_id


def test_news_title_dedup_across_rotating_google_urls_and_top6_alignment(
    tmp_path: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import bot.orchestrator as orch

    db_path = tmp_path / "news_top6.db"
    dash_path = tmp_path / "news_top6_dash.json"

    # Batch 1: two same-headline syndicated articles (curly quote + publisher suffix)
    batch1 = [
        {
            "title": "After key deal, Israel's opposition leader nears coalition - Reuters",
            "link": "https://news.google.com/rss/articles/CBMiAAA111",
            "published_at": "2026-12-02T10:00:00+00:00",
        },
        {
            "title": "After key deal, Israel\u2019s opposition leader nears coalition - AP News",
            "link": "https://news.google.com/rss/articles/CBMiBBB222",
            "published_at": "2026-12-02T10:05:00+00:00",
        },
    ]
    with StateStore(db_path) as state:
        ann1, cnt1 = state.annotate_news("mkt-dedup", batch1)
        assert cnt1 == 1
        assert ann1[0]["is_new"] is True
        assert ann1[1]["is_new"] is False
        assert state.mark_news_seen("mkt-dedup", ann1) >= 1

        # Next run: Google rotates the redirect URL for the same headline -> still recognized as seen
        rotated = [
            {
                "title": "After key deal, Israel's opposition leader nears coalition - Bloomberg",
                "link": "https://news.google.com/rss/articles/CBMiCCC333",
                "published_at": "2026-12-02T10:15:00+00:00",
            }
        ]
        ann2, cnt2 = state.annotate_news("mkt-dedup", rotated)
        assert cnt2 == 0
        assert ann2[0]["is_new"] is False

    # End-to-end Top-6 alignment: an unseen headline at index 6 (7th item) must NOT trigger re-forecast
    now = datetime.now(timezone.utc)
    end_iso = (now + timedelta(days=5)).isoformat()
    top6_seen = [
        {
            "title": f"Seen top headline {i} on European inflation policy - Wire{i}",
            "link": f"https://news.example/seen-{i}",
            "published_at": "2026-12-02T09:00:00+00:00",
        }
        for i in range(6)
    ]
    with StateStore(db_path) as state:
        state.mark_news_seen("mkt-top6", top6_seen)
        state.record_forecast(
            {
                "ts": (now - timedelta(minutes=20)).isoformat(),
                "market_id": "mkt-top6",
                "question": "Will Eurozone inflation stay above 2.0% in December 2026?",
                "category": "economics",
                "end_date": end_iso,
                "market_price": "0.5600",
                "p_blind": "0.6000",
                "p_blended": "0.5800",
                "confidence": "0.7000",
                "catalyst_freshness": "recent_24h",
                "edge_net": "0.0200",
                "strategy_type": "news_lag",
                "resolution_risk": "low",
                "reasoning": {},
            }
        )

    StubClient = _make_cycle_test_client(
        active_markets=[
            {
                "condition_id": "mkt-top6",
                "question": "Will Eurozone inflation stay above 2.0% in December 2026?",
                "category": "economics",
                "event_group_id": "eg-top6",
                "event_title": "Eurozone December 2026 Inflation",
                "description": "Resolves Yes if Eurozone CPI > 2.0%.",
                "end_date": end_iso,
                "clob_token_ids": ["tok-t6-y", "tok-t6-n"],
                "volume_total": "40000",
                "volume_24h": "7000",
                "live_price": {"buy": "0.56"},
                "active": True,
            }
        ]
    )
    llm_calls = {"count": 0}

    class ShouldNotForecast:
        def __init__(self, _cfg: Any) -> None:
            pass

        def forecast(self, **_kwargs: Any) -> Any:
            llm_calls["count"] += 1
            raise AssertionError("Position #7 unseen news must not re-trigger top-6 LLM forecast")

    articles_with_7th_new = [
        dict(a, link=f"https://news.example/rotated-{i}") for i, a in enumerate(top6_seen)
    ] + [
        {
            "title": "Brand new headline at index 7 outside prompt limit - Wire7",
            "link": "https://news.example/unseen-7",
            "published_at": "2026-12-02T11:00:00+00:00",
        }
    ]
    cfg = BotConfig(
        polysim_api_key="x",
        gemini_api_key="y",
        dry_run=False,
        forecast_only=True,
        db_path=db_path,
        dashboard_json_path=dash_path,
    )
    monkeypatch.setattr(orch.BotConfig, "from_env", classmethod(lambda cls, **_kw: cfg))
    monkeypatch.setattr(orch, "PolySimWrapper", StubClient)
    monkeypatch.setattr(orch, "Superforecaster", ShouldNotForecast)
    monkeypatch.setattr(orch, "fetch_market_news", lambda *_a, **_kw: list(articles_with_7th_new))

    assert orch.run_cycle(forecast_only_override=True, cycle_key="top6-check") == 0
    assert llm_calls["count"] == 0
    with StateStore(db_path) as state:
        evals = state.get_candidate_evaluations(cycle_key="top6-check")
        assert len(evals) == 1
        assert evals[0]["outcome_action"] == "skipped_cooldown"


def test_build_news_query_expands_fed_to_federal_reserve() -> None:
    q = build_news_query("Will the Fed increase interest rates by 25 bps after the December 2026 meeting?")
    assert "Federal Reserve" in q
    assert "Pedro" in build_news_query("Will Pedro Sánchez open the library?")


def test_forecast_only_stays_on_pinned_model_without_silent_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import bot.forecaster as fc_mod

    models_called: list[str] = []
    monkeypatch.setattr(fc_mod.time, "sleep", lambda _sec: None)

    class Always503Client:
        def __init__(self, **_kwargs: Any) -> None:
            self.models = SimpleNamespace(generate_content=self._gen)

        def _gen(self, *, model: str, contents: str, config: Any) -> Any:
            models_called.append(model)
            raise RuntimeError("503 UNAVAILABLE")

    monkeypatch.setattr(fc_mod.genai, "Client", Always503Client)

    cfg = BotConfig(
        polysim_api_key="x",
        gemini_api_key="y",
        gemini_model="gemini-3.5-flash-lite",
        forecast_only=True,
    )
    fc = Superforecaster(cfg)
    with pytest.raises(ForecastFailedError) as exc_info:
        fc.forecast(
            question="Will pinned model avoid silent fallback?",
            description="Clear rules",
            end_date_iso="2026-12-10T00:00:00+00:00",
            market_price_yes=Decimal("0.50"),
            news_articles=[],
        )
    assert exc_info.value.api_attempts == 2
    assert models_called == ["gemini-3.5-flash-lite", "gemini-3.5-flash-lite"]


def test_gamma_rules_enrichment_cached_and_idle_cooldown_skips_commit(
    tmp_path: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import bot.orchestrator as orch

    db_path = tmp_path / "gamma_idle.db"
    dash_path = tmp_path / "gamma_idle_dash.json"
    now = datetime.now(timezone.utc)
    end_iso = (now + timedelta(days=5)).isoformat()
    rules_calls = {"count": 0}
    captured_prompts: list[str] = []

    BaseStubClient = _make_cycle_test_client(
        active_markets=[
            {
                "condition_id": "mkt-gamma-1",
                "slug": "israel-gov-dec-6",
                "question": "Next Israeli government formed by December 6, 2026?",
                "category": "politics",
                "event_group_id": "eg-isr-1",
                "event_title": "Next Israeli government formed by...?",
                # PolySim deliberately omits description/rules
                "end_date": end_iso,
                "clob_token_ids": ["tok-isr-y", "tok-isr-n"],
                "volume_total": "50000",
                "volume_24h": "9000",
                "live_price": {"buy": "0.145"},
                "active": True,
            }
        ],
        market_details={
            "mkt-gamma-1": {
                "condition_id": "mkt-gamma-1",
                "event_title": "Next Israeli government formed by...?",
            }
        },
    )

    class GammaAwareClient(BaseStubClient):  # type: ignore[valid-type, misc]
        def get_market_rules(self, condition_id: str, slug: str = "", timeout: float = 5.0) -> str:
            rules_calls["count"] += 1
            return "Resolves Yes only if a new Government of Israel is officially sworn in by Dec 6, 2026."

    class CapturingForecaster:
        def __init__(self, cfg: Any) -> None:
            self.cfg = cfg

        def forecast(self, **kwargs: Any) -> Any:
            prompt = f"Q={kwargs['question']}\nDESC={kwargs['description']}"
            captured_prompts.append(prompt)
            return SimpleNamespace(
                p_blind=Decimal("0.1800"),
                p_blended=Decimal("0.1550"),
                confidence=Decimal("0.7500"),
                catalyst_freshness="recent_24h",
                resolution_risk="low",
                resolution_note="Requires official swearing-in.",
                base_rate=Decimal("0.1500"),
                bull_case="Coalition talks",
                bear_case="Swearing-in takes longer",
                summary_de="Vereidigung bis 6. Dez bleibt knapp.",
                model_used=self.cfg.gemini_model,
                raw_reasoning={"summary_de": "Vereidigung bis 6. Dez bleibt knapp."},
                api_attempts=1,
                prompt_text=prompt,
            )

    cfg = BotConfig(
        polysim_api_key="x",
        gemini_api_key="y",
        dry_run=False,
        forecast_only=True,
        db_path=db_path,
        dashboard_json_path=dash_path,
    )
    monkeypatch.setattr(orch.BotConfig, "from_env", classmethod(lambda cls, **_kw: cfg))
    monkeypatch.setattr(orch, "PolySimWrapper", GammaAwareClient)
    monkeypatch.setattr(orch, "Superforecaster", CapturingForecaster)
    monkeypatch.setattr(orch, "fetch_market_news", lambda *_a, **_kw: [])

    # Run 1: fetches Gamma rules once, caches them, embeds in prompt, writes dashboard JSON
    assert orch.run_cycle(forecast_only_override=True, cycle_key="gamma-r1") == 0
    assert rules_calls["count"] == 1
    assert len(captured_prompts) == 1
    assert "officially sworn in by Dec 6, 2026" in captured_prompts[0]
    assert dash_path.exists()
    first_mtime_ns = dash_path.stat().st_mtime_ns
    first_content = dash_path.read_text(encoding="utf-8")

    with StateStore(db_path) as state:
        recs = state.get_forecast_records("mkt-gamma-1")
        assert len(recs) == 1
        assert "officially sworn in by Dec 6, 2026" in recs[0]["context_used"]["rules"]
        assert "officially sworn in by Dec 6, 2026" in recs[0]["context_used"]["prompt_text"]
        assert state.get_cached_market_rules("mkt-gamma-1") is not None

    # Run 2 (new cycle 5 min later, cooldown idle, no new news/fills/resolutions): skips dashboard rewrite
    dash_path.write_text("{\"sentinel\":true}", encoding="utf-8")
    assert orch.run_cycle(forecast_only_override=True, cycle_key="gamma-r2") == 0
    assert rules_calls["count"] == 1
    assert dash_path.read_text(encoding="utf-8") == "{\"sentinel\":true}"
    assert first_mtime_ns >= 0 and first_content  # Run 1 produced real dashboard payload
