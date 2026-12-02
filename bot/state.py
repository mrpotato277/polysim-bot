"""SQLite state persistence for news deduplication, forecasts, trade journal, and equity snapshots."""

from __future__ import annotations

import hashlib
import json
import sqlite3
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path
from typing import Any

from bot.math_utils import to_decimal
from bot.news import normalize_news_title


_CONFIRMED_JOURNAL_STATUSES = {"PENDING", "FILLED", "SUBMITTED", "PARTIALLY_FILLED", "OPEN", "CANCELLED"}
_NON_FINAL_STATUSES = {"PENDING", "OPEN", "SUBMITTED", "PARTIALLY_FILLED"}


def is_fully_executed_trade(
    *,
    dry_run: Any,
    status: Any,
    quantity: Any,
    filled_quantity: Any,
) -> bool:
    """Count only live orders that reached FILLED with confirmed fill >= requested."""
    if bool(dry_run):
        return False
    if str(status or "").strip().upper() != "FILLED":
        return False
    requested = to_decimal(quantity, "0")
    if requested <= Decimal("0") or filled_quantity is None or str(filled_quantity).strip() == "":
        return False
    filled = to_decimal(filled_quantity, "-1")
    return filled >= requested


def _merge_filled_quantity(old_val: Any, new_val: Any) -> str | None:
    """Preserve monotonic cumulative fill quantity without turning missing into 0."""
    old_str = str(old_val) if old_val is not None and str(old_val).strip() != "" else None
    if new_val is None or str(new_val).strip() == "":
        return old_str
    new_dec = to_decimal(new_val, "-1")
    if new_dec < Decimal("0"):
        return old_str
    if old_str is not None:
        old_dec = to_decimal(old_str, "-1")
        if old_dec >= Decimal("0") and old_dec > new_dec:
            return old_str
    return str(new_val)


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def hash_text(value: str) -> str:
    return hashlib.sha256(value.strip().encode("utf-8")).hexdigest()[:32]


class StateStore:
    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(self.db_path))
        self.conn.row_factory = sqlite3.Row
        self._init_schema()

    def close(self) -> None:
        self.conn.close()

    def __enter__(self) -> "StateStore":
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def _init_schema(self) -> None:
        cur = self.conn.cursor()
        cur.executescript(
            """
            CREATE TABLE IF NOT EXISTS seen_news (
                url_hash TEXT PRIMARY KEY,
                market_id TEXT NOT NULL,
                title TEXT NOT NULL,
                published_at TEXT,
                first_seen_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS forecasts (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ts TEXT NOT NULL,
                market_id TEXT NOT NULL,
                question TEXT NOT NULL,
                category TEXT NOT NULL,
                end_date TEXT,
                market_price TEXT NOT NULL,
                p_blind TEXT NOT NULL,
                p_blended TEXT NOT NULL,
                confidence TEXT NOT NULL,
                catalyst_freshness TEXT NOT NULL,
                edge_net TEXT NOT NULL,
                strategy_type TEXT NOT NULL,
                resolution_risk TEXT NOT NULL,
                reasoning_json TEXT NOT NULL,
                resolved_outcome TEXT,
                brier_score TEXT,
                last_checked_ts TEXT DEFAULT ''
            );
            CREATE INDEX IF NOT EXISTS idx_forecasts_market_ts ON forecasts(market_id, ts);

            CREATE TABLE IF NOT EXISTS trade_journal (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ts TEXT NOT NULL,
                client_order_id TEXT UNIQUE NOT NULL,
                order_id TEXT,
                market_id TEXT NOT NULL,
                question TEXT NOT NULL,
                outcome TEXT NOT NULL,
                side TEXT NOT NULL,
                order_mode TEXT NOT NULL,
                price TEXT NOT NULL,
                quantity TEXT NOT NULL,
                notional_usd TEXT NOT NULL,
                est_fee_usd TEXT NOT NULL,
                edge_net TEXT NOT NULL,
                strategy_type TEXT NOT NULL,
                status TEXT NOT NULL,
                dry_run INTEGER NOT NULL,
                rationale TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_trade_journal_ts ON trade_journal(ts);

            CREATE TABLE IF NOT EXISTS equity_snapshots (
                ts TEXT PRIMARY KEY,
                cash_usd TEXT NOT NULL,
                positions_value_usd TEXT NOT NULL,
                equity_usd TEXT NOT NULL,
                deployed_pct TEXT NOT NULL,
                unrealized_pnl_usd TEXT NOT NULL,
                realized_pnl_usd TEXT NOT NULL,
                open_positions_count INTEGER NOT NULL,
                circuit_breaker_active INTEGER NOT NULL
            );

            CREATE TABLE IF NOT EXISTS run_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ts TEXT NOT NULL,
                dry_run INTEGER NOT NULL,
                markets_scanned INTEGER NOT NULL,
                candidates_found INTEGER NOT NULL,
                llm_calls INTEGER NOT NULL,
                trades_attempted INTEGER NOT NULL,
                trades_executed INTEGER NOT NULL,
                errors_json TEXT NOT NULL,
                duration_sec REAL NOT NULL
            );

            CREATE TABLE IF NOT EXISTS trade_executions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                execution_key TEXT UNIQUE NOT NULL,
                order_id TEXT NOT NULL,
                parent_order_id TEXT,
                parent_client_order_id TEXT,
                child_client_order_id TEXT,
                market_id TEXT NOT NULL,
                side TEXT NOT NULL,
                outcome TEXT NOT NULL,
                price TEXT NOT NULL,
                quantity TEXT NOT NULL,
                notional_usd TEXT NOT NULL,
                fee_usd TEXT NOT NULL,
                status TEXT NOT NULL,
                filled_at TEXT NOT NULL,
                created_at TEXT,
                attribution_status TEXT NOT NULL,
                imported_at TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_trade_exec_parent_oid ON trade_executions(parent_order_id);
            CREATE INDEX IF NOT EXISTS idx_trade_exec_parent_coid ON trade_executions(parent_client_order_id);
            CREATE INDEX IF NOT EXISTS idx_trade_exec_filled_at ON trade_executions(filled_at);

            CREATE TABLE IF NOT EXISTS sync_state (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS forecast_records (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                dedup_key TEXT NOT NULL UNIQUE,
                ts TEXT NOT NULL,
                market_id TEXT NOT NULL,
                event_group_id TEXT NOT NULL DEFAULT '',
                question TEXT NOT NULL,
                category TEXT NOT NULL DEFAULT '',
                end_date TEXT,
                market_price TEXT NOT NULL,
                market_price_observed_at TEXT NOT NULL,
                context_status TEXT NOT NULL DEFAULT 'complete',
                context_reason TEXT NOT NULL DEFAULT '',
                context_used_json TEXT NOT NULL,
                model_version TEXT NOT NULL,
                prompt_version TEXT NOT NULL,
                code_version TEXT NOT NULL,
                config_version TEXT NOT NULL,
                p_blind TEXT NOT NULL,
                p_blended TEXT NOT NULL,
                confidence TEXT NOT NULL DEFAULT '0.0000',
                catalyst_freshness TEXT NOT NULL DEFAULT '',
                edge_net TEXT NOT NULL DEFAULT '0.0000',
                strategy_type TEXT NOT NULL DEFAULT '',
                resolution_risk TEXT NOT NULL DEFAULT '',
                reasoning_json TEXT NOT NULL DEFAULT '{}',
                forecast_only INTEGER NOT NULL DEFAULT 0
            );
            CREATE INDEX IF NOT EXISTS idx_forecast_records_market ON forecast_records(market_id);

            CREATE TABLE IF NOT EXISTS forecast_resolutions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                forecast_id INTEGER NOT NULL UNIQUE REFERENCES forecast_records(id),
                market_id TEXT NOT NULL,
                resolved_outcome TEXT NOT NULL,
                resolved_at TEXT NOT NULL,
                brier_blended TEXT NOT NULL,
                brier_blind TEXT NOT NULL,
                brier_market TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_forecast_resolutions_market ON forecast_resolutions(market_id);

            CREATE TABLE IF NOT EXISTS candidate_evaluations (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                dedup_key TEXT NOT NULL UNIQUE,
                cycle_key TEXT NOT NULL DEFAULT '',
                scanner_rank INTEGER,
                ts TEXT NOT NULL,
                market_id TEXT NOT NULL,
                event_group_id TEXT NOT NULL DEFAULT '',
                question TEXT NOT NULL,
                event_title TEXT NOT NULL DEFAULT '',
                rules TEXT NOT NULL DEFAULT '',
                market_price TEXT NOT NULL DEFAULT '',
                market_price_observed_at TEXT NOT NULL DEFAULT '',
                context_status TEXT NOT NULL,
                context_reason TEXT NOT NULL DEFAULT '',
                outcome_action TEXT NOT NULL,
                forecast_record_id INTEGER REFERENCES forecast_records(id)
            );
            CREATE INDEX IF NOT EXISTS idx_cand_eval_market_ctx
                ON candidate_evaluations(market_id, context_status);

            CREATE TABLE IF NOT EXISTS forecast_market_checks (
                market_id TEXT PRIMARY KEY,
                last_checked_ts TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS market_rules_cache (
                market_id TEXT PRIMARY KEY,
                rules TEXT NOT NULL,
                fetched_at TEXT NOT NULL
            );
            """
        )
        eval_columns = {row["name"] for row in cur.execute("PRAGMA table_info(candidate_evaluations)")}
        if "cycle_key" not in eval_columns:
            cur.execute("ALTER TABLE candidate_evaluations ADD COLUMN cycle_key TEXT NOT NULL DEFAULT ''")
        if "scanner_rank" not in eval_columns:
            cur.execute("ALTER TABLE candidate_evaluations ADD COLUMN scanner_rank INTEGER")
        cur.execute("CREATE INDEX IF NOT EXISTS idx_cand_eval_cycle ON candidate_evaluations(cycle_key)")
        journal_columns = {row["name"] for row in cur.execute("PRAGMA table_info(trade_journal)")}
        if "filled_quantity" not in journal_columns:
            cur.execute("ALTER TABLE trade_journal ADD COLUMN filled_quantity TEXT")
        if "fully_executed_origin" not in journal_columns:
            cur.execute("ALTER TABLE trade_journal ADD COLUMN fully_executed_origin TEXT")
        if "fully_executed_at" not in journal_columns:
            cur.execute("ALTER TABLE trade_journal ADD COLUMN fully_executed_at TEXT")
            legacy_rows = cur.execute(
                "SELECT id, ts, dry_run, status, quantity, filled_quantity FROM trade_journal"
            ).fetchall()
            for r in legacy_rows:
                if is_fully_executed_trade(
                    dry_run=r["dry_run"],
                    status=r["status"],
                    quantity=r["quantity"],
                    filled_quantity=r["filled_quantity"],
                ):
                    cur.execute(
                        """
                        UPDATE trade_journal
                        SET fully_executed_at = ?, fully_executed_origin = 'migration'
                        WHERE id = ? AND fully_executed_at IS NULL
                        """,
                        (str(r["ts"]), r["id"]),
                    )
        try:
            cur.execute("ALTER TABLE forecasts ADD COLUMN last_checked_ts TEXT DEFAULT ''")
        except sqlite3.OperationalError:
            pass
        self.conn.commit()

    # ── Market rules cache ─────────────────────────────────────────────

    def get_cached_market_rules(self, market_id: str) -> str | None:
        row = self.conn.execute(
            "SELECT rules FROM market_rules_cache WHERE market_id = ?",
            (market_id,),
        ).fetchone()
        return str(row["rules"]) if row is not None else None

    def set_cached_market_rules(self, market_id: str, rules: str) -> None:
        with self.conn:
            self.conn.execute(
                """
                INSERT INTO market_rules_cache (market_id, rules, fetched_at)
                VALUES (?, ?, ?)
                ON CONFLICT(market_id) DO UPDATE SET
                    rules = excluded.rules,
                    fetched_at = excluded.fetched_at
                """,
                (market_id, str(rules or ""), utc_now_iso()),
            )

    # ── News deduplication ─────────────────────────────────────────────

    @staticmethod
    def _news_dedup_keys(market_id: str, art: dict[str, Any]) -> tuple[str, str | None]:
        key_basis = art.get("link") or art.get("title") or ""
        url_hash = hash_text(f"{market_id}::{key_basis}")
        norm_title = normalize_news_title(str(art.get("title") or ""))
        title_hash = hash_text(f"{market_id}::title::{norm_title}") if norm_title else None
        return url_hash, title_hash

    def annotate_news(
        self, market_id: str, articles: list[dict[str, Any]]
    ) -> tuple[list[dict[str, Any]], int]:
        """Read-only check: annotate articles with is_new without writing to seen_news."""
        cur = self.conn.cursor()
        new_count = 0
        annotated: list[dict[str, Any]] = []
        batch_seen_keys: set[str] = set()
        for art in articles:
            url_hash, title_hash = self._news_dedup_keys(market_id, art)
            if url_hash in batch_seen_keys or (title_hash and title_hash in batch_seen_keys):
                is_new = False
            elif title_hash:
                row = cur.execute(
                    "SELECT 1 FROM seen_news WHERE url_hash = ? OR url_hash = ? LIMIT 1",
                    (url_hash, title_hash),
                ).fetchone()
                is_new = row is None
            else:
                row = cur.execute(
                    "SELECT 1 FROM seen_news WHERE url_hash = ? LIMIT 1",
                    (url_hash,),
                ).fetchone()
                is_new = row is None

            batch_seen_keys.add(url_hash)
            if title_hash:
                batch_seen_keys.add(title_hash)
            if is_new:
                new_count += 1
            item = dict(art)
            item["is_new"] = is_new
            annotated.append(item)
        return annotated, new_count

    def mark_news_seen(self, market_id: str, articles: list[dict[str, Any]]) -> int:
        """Persist articles into seen_news after evaluation. Returns count of newly seen articles."""
        cur = self.conn.cursor()
        now_iso = utc_now_iso()
        inserted = 0
        any_sql_insert = False
        for art in articles:
            url_hash, title_hash = self._news_dedup_keys(market_id, art)
            title_str = str(art.get("title", ""))[:300]
            pub_at = art.get("published_at")
            cur.execute(
                "INSERT OR IGNORE INTO seen_news (url_hash, market_id, title, published_at, first_seen_at) "
                "VALUES (?, ?, ?, ?, ?)",
                (url_hash, market_id, title_str, pub_at, now_iso),
            )
            url_added = cur.rowcount > 0
            title_added = False
            if title_hash and title_hash != url_hash:
                cur.execute(
                    "INSERT OR IGNORE INTO seen_news (url_hash, market_id, title, published_at, first_seen_at) "
                    "VALUES (?, ?, ?, ?, ?)",
                    (title_hash, market_id, title_str, pub_at, now_iso),
                )
                title_added = cur.rowcount > 0
            if url_added or title_added:
                inserted += 1
                any_sql_insert = True
        if any_sql_insert:
            self.conn.commit()
        return inserted

    def filter_and_record_news(
        self, market_id: str, articles: list[dict[str, Any]]
    ) -> tuple[list[dict[str, Any]], int]:
        """Return all articles annotated with is_new and record unseen ones."""
        annotated, new_count = self.annotate_news(market_id, articles)
        if new_count > 0:
            self.mark_news_seen(market_id, annotated)
        return annotated, new_count

    # ── Forecasts & Brier calibration ──────────────────────────────────

    def record_forecast(self, data: dict[str, Any]) -> int:
        cur = self.conn.cursor()
        cur.execute(
            """
            INSERT INTO forecasts (
                ts, market_id, question, category, end_date,
                market_price, p_blind, p_blended, confidence,
                catalyst_freshness, edge_net, strategy_type,
                resolution_risk, reasoning_json, resolved_outcome, brier_score
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, NULL)
            """,
            (
                data.get("ts") or utc_now_iso(),
                data["market_id"],
                data["question"],
                data["category"],
                data.get("end_date"),
                str(data["market_price"]),
                str(data["p_blind"]),
                str(data["p_blended"]),
                str(data["confidence"]),
                data["catalyst_freshness"],
                str(data["edge_net"]),
                data["strategy_type"],
                data["resolution_risk"],
                json.dumps(data["reasoning"], ensure_ascii=False),
            ),
        )
        self.conn.commit()
        return int(cur.lastrowid)

    def get_latest_forecast(self, market_id: str) -> dict[str, Any] | None:
        row = self.conn.execute(
            "SELECT * FROM forecasts WHERE market_id = ? ORDER BY id DESC LIMIT 1",
            (market_id,),
        ).fetchone()
        return self._forecast_row_to_dict(row) if row else None

    def get_recent_forecast_time(self, market_id: str) -> datetime | None:
        row = self.conn.execute(
            "SELECT ts FROM forecasts WHERE market_id = ? ORDER BY id DESC LIMIT 1",
            (market_id,),
        ).fetchone()
        if not row:
            return None
        try:
            return datetime.fromisoformat(row["ts"])
        except ValueError:
            return None

    def list_unresolved_forecast_market_ids(self, limit: int = 50) -> list[str]:
        rows = self.conn.execute(
            """
            SELECT market_id,
                   MAX(last_chk) AS last_chk,
                   MIN(first_id) AS first_id
            FROM (
                SELECT market_id,
                       COALESCE(last_checked_ts, '') AS last_chk,
                       id AS first_id
                FROM forecasts
                WHERE brier_score IS NULL
                UNION ALL
                SELECT fr.market_id,
                       COALESCE(fmc.last_checked_ts, '') AS last_chk,
                       fr.id AS first_id
                FROM forecast_records fr
                LEFT JOIN forecast_resolutions res ON res.forecast_id = fr.id
                LEFT JOIN forecast_market_checks fmc ON fmc.market_id = fr.market_id
                WHERE res.id IS NULL
            )
            GROUP BY market_id
            ORDER BY last_chk ASC, first_id ASC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()
        return [str(r["market_id"]) for r in rows]

    def mark_forecast_market_checked(self, market_id: str) -> None:
        now_iso = utc_now_iso()
        with self.conn:
            self.conn.execute(
                "UPDATE forecasts SET last_checked_ts = ? WHERE market_id = ? AND brier_score IS NULL",
                (now_iso, market_id),
            )
            self.conn.execute(
                """
                INSERT INTO forecast_market_checks (market_id, last_checked_ts)
                VALUES (?, ?)
                ON CONFLICT(market_id) DO UPDATE SET last_checked_ts = excluded.last_checked_ts
                """,
                (market_id, now_iso),
            )

    def update_resolved_market_brier(self, market_id: str, resolved_yes: bool) -> int:
        outcome_label = "Yes" if resolved_yes else "No"
        y = Decimal("1") if resolved_yes else Decimal("0")
        rows = self.conn.execute(
            "SELECT id, p_blended FROM forecasts WHERE market_id = ? AND brier_score IS NULL",
            (market_id,),
        ).fetchall()
        updated = 0
        for r in rows:
            p = Decimal(str(r["p_blended"]))
            brier = (p - y) ** 2
            self.conn.execute(
                "UPDATE forecasts SET resolved_outcome = ?, brier_score = ? WHERE id = ?",
                (outcome_label, f"{brier:.6f}", r["id"]),
            )
            updated += 1
        if updated:
            self.conn.commit()
        res_updated = self.record_forecast_resolution(market_id, resolved_yes)
        return updated if updated > 0 else res_updated

    # ── Immutable versioned forecasts & separate resolutions ───────────

    @staticmethod
    def _build_immutable_forecast_params(data: dict[str, Any]) -> tuple[str, tuple[Any, ...]]:
        ts_val = str(data.get("ts") or utc_now_iso())
        dedup_key = str(
            data.get("dedup_key")
            or hash_text(f"{data['market_id']}::{ts_val}::{data.get('strategy_type') or ''}")
        )
        context_used = data.get("context_used")
        if not isinstance(context_used, str):
            context_used_json = json.dumps(
                context_used if context_used is not None else {},
                ensure_ascii=False,
                sort_keys=True,
            )
        else:
            context_used_json = context_used
        reasoning = data.get("reasoning")
        if not isinstance(reasoning, str):
            reasoning_json = json.dumps(
                reasoning if reasoning is not None else {},
                ensure_ascii=False,
                sort_keys=True,
            )
        else:
            reasoning_json = reasoning
        params = (
            dedup_key,
            ts_val,
            str(data["market_id"]),
            str(data.get("event_group_id") or ""),
            str(data["question"]),
            str(data.get("category") or ""),
            data.get("end_date"),
            str(data["market_price"]),
            str(data.get("market_price_observed_at") or ts_val),
            str(data.get("context_status") or "complete"),
            str(data.get("context_reason") or ""),
            context_used_json,
            str(data["model_version"]),
            str(data["prompt_version"]),
            str(data["code_version"]),
            str(data["config_version"]),
            str(data["p_blind"]),
            str(data["p_blended"]),
            str(data.get("confidence") or "0.0000"),
            str(data.get("catalyst_freshness") or ""),
            str(data.get("edge_net") or "0.0000"),
            str(data.get("strategy_type") or ""),
            str(data.get("resolution_risk") or ""),
            reasoning_json,
            1 if data.get("forecast_only") else 0,
        )
        return dedup_key, params

    def _insert_immutable_forecast_in_tx(
        self, cur: sqlite3.Cursor, data: dict[str, Any]
    ) -> tuple[int, bool]:
        dedup_key, params = self._build_immutable_forecast_params(data)
        cur.execute(
            """
            INSERT OR IGNORE INTO forecast_records (
                dedup_key, ts, market_id, event_group_id, question, category, end_date,
                market_price, market_price_observed_at,
                context_status, context_reason, context_used_json,
                model_version, prompt_version, code_version, config_version,
                p_blind, p_blended, confidence, catalyst_freshness,
                edge_net, strategy_type, resolution_risk, reasoning_json, forecast_only
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            params,
        )
        if cur.rowcount == 1:
            return int(cur.lastrowid), True
        existing = cur.execute(
            "SELECT id FROM forecast_records WHERE dedup_key = ?",
            (dedup_key,),
        ).fetchone()
        return (int(existing["id"]) if existing else 0), False

    @staticmethod
    def _insert_legacy_forecast_in_tx(cur: sqlite3.Cursor, data: dict[str, Any]) -> int:
        reasoning = data.get("reasoning")
        reasoning_json = (
            reasoning
            if isinstance(reasoning, str)
            else json.dumps(reasoning if reasoning is not None else {}, ensure_ascii=False)
        )
        cur.execute(
            """
            INSERT INTO forecasts (
                ts, market_id, question, category, end_date,
                market_price, p_blind, p_blended, confidence,
                catalyst_freshness, edge_net, strategy_type,
                resolution_risk, reasoning_json, resolved_outcome, brier_score
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, NULL)
            """,
            (
                data.get("ts") or utc_now_iso(),
                data["market_id"],
                data["question"],
                data.get("category") or "",
                data.get("end_date"),
                str(data["market_price"]),
                str(data["p_blind"]),
                str(data["p_blended"]),
                str(data["confidence"]),
                str(data.get("catalyst_freshness") or ""),
                str(data["edge_net"]),
                str(data.get("strategy_type") or ""),
                str(data.get("resolution_risk") or ""),
                reasoning_json,
            ),
        )
        return int(cur.lastrowid)

    @staticmethod
    def _insert_candidate_evaluation_in_tx(
        cur: sqlite3.Cursor, data: dict[str, Any]
    ) -> tuple[int, bool]:
        ts_val = str(data.get("ts") or utc_now_iso())
        dedup_key = str(
            data.get("dedup_key")
            or hash_text(f"{data['market_id']}::{ts_val}::{data.get('outcome_action') or ''}")
        )
        cur.execute(
            """
            INSERT OR IGNORE INTO candidate_evaluations (
                dedup_key, cycle_key, scanner_rank, ts, market_id, event_group_id, question,
                event_title, rules, market_price, market_price_observed_at,
                context_status, context_reason, outcome_action, forecast_record_id
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                dedup_key,
                str(data.get("cycle_key") or ""),
                data.get("scanner_rank"),
                ts_val,
                str(data["market_id"]),
                str(data.get("event_group_id") or ""),
                str(data["question"]),
                str(data.get("event_title") or ""),
                str(data.get("rules") or ""),
                str(data.get("market_price") or ""),
                str(data.get("market_price_observed_at") or ""),
                str(data["context_status"]),
                str(data.get("context_reason") or ""),
                str(data["outcome_action"]),
                data.get("forecast_record_id"),
            ),
        )
        if cur.rowcount == 1:
            return int(cur.lastrowid), True
        existing = cur.execute(
            "SELECT id FROM candidate_evaluations WHERE dedup_key = ?",
            (dedup_key,),
        ).fetchone()
        return (int(existing["id"]) if existing else 0), False

    def has_immutable_forecast(self, dedup_key: str) -> bool:
        row = self.conn.execute(
            "SELECT 1 FROM forecast_records WHERE dedup_key = ? LIMIT 1",
            (dedup_key,),
        ).fetchone()
        return row is not None

    def has_candidate_evaluation(self, dedup_key: str) -> bool:
        row = self.conn.execute(
            "SELECT 1 FROM candidate_evaluations WHERE dedup_key = ? LIMIT 1",
            (dedup_key,),
        ).fetchone()
        return row is not None

    def record_immutable_forecast(self, data: dict[str, Any]) -> tuple[int, bool]:
        """Insert a strictly immutable forecast snapshot; duplicate dedup_key is ignored without mutation."""
        with self.conn:
            return self._insert_immutable_forecast_in_tx(self.conn.cursor(), data)

    def record_forecast_bundle(
        self,
        *,
        immutable_data: dict[str, Any],
        legacy_data: dict[str, Any],
        evaluation_data: dict[str, Any],
        after_immutable_hook: Any | None = None,
    ) -> tuple[int, bool]:
        """Atomically persist immutable forecast_records, legacy forecasts, and linked candidate_evaluations."""
        with self.conn:
            cur = self.conn.cursor()
            fc_rec_id, inserted = self._insert_immutable_forecast_in_tx(cur, immutable_data)
            if after_immutable_hook is not None:
                after_immutable_hook()
            if inserted:
                self._insert_legacy_forecast_in_tx(cur, legacy_data)
            eval_payload = dict(evaluation_data)
            eval_payload["forecast_record_id"] = fc_rec_id
            eval_payload["outcome_action"] = "forecasted"
            self._insert_candidate_evaluation_in_tx(cur, eval_payload)
            return fc_rec_id, inserted

    def ensure_forecast_bundle_links(
        self,
        *,
        fc_dedup_key: str,
        eval_dedup_key: str,
        cycle_key: str = "",
        scanner_rank: int | None = None,
        event_title: str = "",
        rules: str = "",
    ) -> bool:
        """Repair missing legacy forecasts or candidate_evaluations rows for an existing forecast_records row."""
        with self.conn:
            cur = self.conn.cursor()
            row = cur.execute(
                "SELECT * FROM forecast_records WHERE dedup_key = ?",
                (fc_dedup_key,),
            ).fetchone()
            if row is None:
                return False

            repaired = False
            fc_id = int(row["id"])
            existing_legacy = cur.execute(
                "SELECT 1 FROM forecasts WHERE market_id = ? AND ts = ? LIMIT 1",
                (row["market_id"], row["ts"]),
            ).fetchone()
            if existing_legacy is None:
                self._insert_legacy_forecast_in_tx(
                    cur,
                    {
                        "ts": row["ts"],
                        "market_id": row["market_id"],
                        "question": row["question"],
                        "category": row["category"],
                        "end_date": row["end_date"],
                        "market_price": row["market_price"],
                        "p_blind": row["p_blind"],
                        "p_blended": row["p_blended"],
                        "confidence": row["confidence"],
                        "catalyst_freshness": row["catalyst_freshness"],
                        "edge_net": row["edge_net"],
                        "strategy_type": row["strategy_type"],
                        "resolution_risk": row["resolution_risk"],
                        "reasoning": row["reasoning_json"],
                    },
                )
                repaired = True

            try:
                ctx_used = json.loads(row["context_used_json"]) if row["context_used_json"] else {}
            except Exception:
                ctx_used = {}
            eff_ev = event_title or str(ctx_used.get("event_title") or "")
            eff_rules = rules or str(ctx_used.get("rules") or "")

            _, eval_inserted = self._insert_candidate_evaluation_in_tx(
                cur,
                {
                    "dedup_key": eval_dedup_key,
                    "cycle_key": cycle_key,
                    "scanner_rank": scanner_rank,
                    "ts": row["ts"],
                    "market_id": row["market_id"],
                    "event_group_id": row["event_group_id"],
                    "question": row["question"],
                    "event_title": eff_ev,
                    "rules": eff_rules,
                    "market_price": row["market_price"],
                    "market_price_observed_at": row["market_price_observed_at"],
                    "context_status": row["context_status"] or "complete",
                    "context_reason": row["context_reason"] or "",
                    "outcome_action": "forecasted",
                    "forecast_record_id": fc_id,
                },
            )
            if eval_inserted:
                repaired = True
            return repaired

    @staticmethod
    def _immutable_forecast_row_to_dict(row: sqlite3.Row) -> dict[str, Any]:
        d = dict(row)
        try:
            d["context_used"] = json.loads(d.pop("context_used_json"))
        except Exception:
            d["context_used"] = {}
        try:
            d["reasoning"] = json.loads(d.pop("reasoning_json"))
        except Exception:
            d["reasoning"] = {}
        d["forecast_only"] = bool(d.get("forecast_only"))
        return d

    def get_forecast_records(self, market_id: str | None = None) -> list[dict[str, Any]]:
        if market_id is not None:
            rows = self.conn.execute(
                "SELECT * FROM forecast_records WHERE market_id = ? ORDER BY id ASC",
                (market_id,),
            ).fetchall()
        else:
            rows = self.conn.execute(
                "SELECT * FROM forecast_records ORDER BY id ASC"
            ).fetchall()
        return [self._immutable_forecast_row_to_dict(r) for r in rows]

    def record_forecast_resolution(
        self,
        market_id: str,
        resolved_yes: bool,
        resolved_at: str | None = None,
    ) -> int:
        """Record market outcome & Brier scores separately by forecast_id without mutating forecast_records."""
        outcome_label = "Yes" if resolved_yes else "No"
        res_ts = resolved_at or utc_now_iso()
        y = Decimal("1") if resolved_yes else Decimal("0")
        rows = self.conn.execute(
            """
            SELECT fr.id, fr.market_price, fr.p_blind, fr.p_blended
            FROM forecast_records fr
            LEFT JOIN forecast_resolutions res ON res.forecast_id = fr.id
            WHERE fr.market_id = ? AND res.id IS NULL
            ORDER BY fr.id ASC
            """,
            (market_id,),
        ).fetchall()
        if not rows:
            return 0
        inserted = 0
        with self.conn:
            for r in rows:
                brier_blended = (Decimal(str(r["p_blended"])) - y) ** 2
                brier_blind = (Decimal(str(r["p_blind"])) - y) ** 2
                brier_market = (Decimal(str(r["market_price"])) - y) ** 2
                cur = self.conn.execute(
                    """
                    INSERT OR IGNORE INTO forecast_resolutions (
                        forecast_id, market_id, resolved_outcome, resolved_at,
                        brier_blended, brier_blind, brier_market
                    ) VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        int(r["id"]),
                        market_id,
                        outcome_label,
                        res_ts,
                        f"{brier_blended:.6f}",
                        f"{brier_blind:.6f}",
                        f"{brier_market:.6f}",
                    ),
                )
                inserted += int(cur.rowcount > 0)
        return inserted

    def get_forecast_resolution(self, forecast_id: int) -> dict[str, Any] | None:
        row = self.conn.execute(
            "SELECT * FROM forecast_resolutions WHERE forecast_id = ?",
            (forecast_id,),
        ).fetchone()
        return dict(row) if row else None

    def list_forecast_resolutions(self, market_id: str | None = None) -> list[dict[str, Any]]:
        if market_id is not None:
            rows = self.conn.execute(
                "SELECT * FROM forecast_resolutions WHERE market_id = ? ORDER BY forecast_id ASC",
                (market_id,),
            ).fetchall()
        else:
            rows = self.conn.execute(
                "SELECT * FROM forecast_resolutions ORDER BY forecast_id ASC"
            ).fetchall()
        return [dict(r) for r in rows]

    def record_candidate_evaluation(self, data: dict[str, Any]) -> tuple[int, bool]:
        """Persist candidate evaluation outcome (including context_incomplete and skips) for coverage tracking."""
        with self.conn:
            return self._insert_candidate_evaluation_in_tx(self.conn.cursor(), data)

    def get_candidate_evaluations(
        self,
        context_status: str | None = None,
        cycle_key: str | None = None,
    ) -> list[dict[str, Any]]:
        clauses: list[str] = []
        params: list[Any] = []
        if context_status is not None:
            clauses.append("context_status = ?")
            params.append(context_status)
        if cycle_key is not None:
            clauses.append("cycle_key = ?")
            params.append(cycle_key)
        where_sql = f"WHERE {' AND '.join(clauses)} " if clauses else ""
        rows = self.conn.execute(
            f"SELECT * FROM candidate_evaluations {where_sql}ORDER BY id ASC",
            tuple(params),
        ).fetchall()
        return [dict(r) for r in rows]

    def get_brier_stats(self) -> tuple[Decimal | None, int]:
        rows = self.conn.execute(
            "SELECT brier_score FROM forecasts WHERE brier_score IS NOT NULL"
        ).fetchall()
        if not rows:
            return None, 0
        scores = [Decimal(str(r["brier_score"])) for r in rows]
        avg = sum(scores) / Decimal(len(scores))
        return avg, len(scores)

    def get_brier_comparison(self) -> dict[str, Any]:
        """Compute event-weighted Brier scores across p_blended, p_blind, and market_price."""
        rows = self.conn.execute(
            """
            SELECT market_id, market_price, p_blind, p_blended, resolved_outcome
            FROM forecasts
            WHERE resolved_outcome IN ('Yes', 'No') AND brier_score IS NOT NULL
            ORDER BY id ASC
            """
        ).fetchall()
        seen_markets: set[str] = set()
        blended_scores: list[Decimal] = []
        blind_scores: list[Decimal] = []
        market_scores: list[Decimal] = []
        for r in rows:
            mid = str(r["market_id"])
            if mid in seen_markets:
                continue
            seen_markets.add(mid)
            y = Decimal("1") if str(r["resolved_outcome"]) == "Yes" else Decimal("0")
            blended_scores.append((Decimal(str(r["p_blended"])) - y) ** 2)
            blind_scores.append((Decimal(str(r["p_blind"])) - y) ** 2)
            market_scores.append((Decimal(str(r["market_price"])) - y) ** 2)

        n = len(seen_markets)
        if n == 0:
            return {
                "brier_blended": None,
                "brier_blind": None,
                "brier_market": None,
                "unique_markets": 0,
                "resolved_rows": 0,
            }
        dn = Decimal(n)
        return {
            "brier_blended": round(float(sum(blended_scores) / dn), 4),
            "brier_blind": round(float(sum(blind_scores) / dn), 4),
            "brier_market": round(float(sum(market_scores) / dn), 4),
            "unique_markets": n,
            "resolved_rows": len(rows),
        }

    def get_recent_forecasts(self, limit: int = 25) -> list[dict[str, Any]]:
        rows = self.conn.execute(
            "SELECT * FROM forecasts ORDER BY id DESC LIMIT ?", (limit,)
        ).fetchall()
        return [self._forecast_row_to_dict(r) for r in rows]

    @staticmethod
    def _forecast_row_to_dict(row: sqlite3.Row) -> dict[str, Any]:
        d = dict(row)
        try:
            d["reasoning"] = json.loads(d.pop("reasoning_json"))
        except Exception:
            d["reasoning"] = {}
        return d

    # ── Trade journal ──────────────────────────────────────────────────

    def record_trade(self, trade: dict[str, Any]) -> int:
        coid = trade["client_order_id"]
        new_oid = str(trade.get("order_id") or "")
        new_status = str(trade["status"])
        new_rationale = str(trade["rationale"])
        is_dry_run = bool(trade.get("dry_run"))
        req_qty = str(trade["quantity"])
        fill_qty = trade.get("filled_quantity")

        with self.conn:
            existing = self.conn.execute(
                """
                SELECT id, order_id, status, rationale, quantity, filled_quantity, dry_run, fully_executed_at
                FROM trade_journal
                WHERE client_order_id = ?
                """,
                (coid,),
            ).fetchone()

            if existing is None:
                now_executed = is_fully_executed_trade(
                    dry_run=is_dry_run,
                    status=new_status,
                    quantity=req_qty,
                    filled_quantity=fill_qty,
                )
                exec_ts = utc_now_iso() if now_executed else None
                exec_origin = "live" if now_executed else None
                self.conn.execute(
                    """
                    INSERT INTO trade_journal (
                        ts, client_order_id, order_id, market_id, question, outcome,
                        side, order_mode, price, quantity, notional_usd, est_fee_usd,
                        edge_net, strategy_type, status, dry_run, rationale, filled_quantity,
                        fully_executed_at, fully_executed_origin
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        trade.get("ts") or utc_now_iso(),
                        coid,
                        new_oid,
                        trade["market_id"],
                        trade["question"],
                        trade["outcome"],
                        trade["side"],
                        trade["order_mode"],
                        str(trade["price"]),
                        req_qty,
                        str(trade["notional_usd"]),
                        str(trade["est_fee_usd"]),
                        str(trade["edge_net"]),
                        trade["strategy_type"],
                        new_status,
                        1 if is_dry_run else 0,
                        new_rationale,
                        fill_qty,
                        exec_ts,
                        exec_origin,
                    ),
                )
                return 1 if now_executed else 0

            old_oid = str(existing["order_id"] or "")
            old_status = str(existing["status"] or "")
            final_oid = new_oid if new_oid else old_oid
            was_executed = existing["fully_executed_at"] is not None

            if new_status.upper() == "ERROR" and old_status.upper() in _CONFIRMED_JOURNAL_STATUSES:
                final_rationale = f"{existing['rationale']} | RETRY_ERR: {new_rationale}"[:500]
                self.conn.execute(
                    "UPDATE trade_journal SET rationale = ? WHERE id = ?",
                    (final_rationale, existing["id"]),
                )
                return 0

            merged_fill = _merge_filled_quantity(existing["filled_quantity"], fill_qty)
            if was_executed:
                final_status = "FILLED"
                if new_status.strip().upper() != "FILLED":
                    final_rationale = (
                        f"{existing['rationale']} | LATE_STATUS_IGNORED: {new_status} @ {utc_now_iso()}"
                    )[:500]
                else:
                    final_rationale = new_rationale
                self.conn.execute(
                    """
                    UPDATE trade_journal
                    SET ts = ?, order_id = ?, price = ?, quantity = ?, notional_usd = ?,
                        est_fee_usd = ?, edge_net = ?, status = ?, rationale = ?,
                        filled_quantity = ?
                    WHERE id = ?
                    """,
                    (
                        trade.get("ts") or utc_now_iso(),
                        final_oid,
                        str(trade["price"]),
                        str(existing["quantity"]),
                        str(trade["notional_usd"]),
                        str(trade["est_fee_usd"]),
                        str(trade["edge_net"]),
                        final_status,
                        final_rationale,
                        merged_fill,
                        existing["id"],
                    ),
                )
                return 0

            self.conn.execute(
                """
                UPDATE trade_journal
                SET ts = ?, order_id = ?, price = ?, quantity = ?, notional_usd = ?,
                    est_fee_usd = ?, edge_net = ?, status = ?, rationale = ?,
                    filled_quantity = ?
                WHERE id = ?
                """,
                (
                    trade.get("ts") or utc_now_iso(),
                    final_oid,
                    str(trade["price"]),
                    req_qty,
                    str(trade["notional_usd"]),
                    str(trade["est_fee_usd"]),
                    str(trade["edge_net"]),
                    new_status,
                    new_rationale,
                    merged_fill,
                    existing["id"],
                ),
            )
            if is_fully_executed_trade(
                dry_run=existing["dry_run"],
                status=new_status,
                quantity=req_qty,
                filled_quantity=merged_fill,
            ):
                cur = self.conn.execute(
                    """
                    UPDATE trade_journal
                    SET fully_executed_at = ?, fully_executed_origin = 'live'
                    WHERE id = ? AND fully_executed_at IS NULL
                    """,
                    (utc_now_iso(), existing["id"]),
                )
                return int(cur.rowcount)
            return 0

    def get_trade_by_identifier(
        self,
        *,
        client_order_id: str | None = None,
        order_id: str | None = None,
    ) -> dict[str, Any] | None:
        if client_order_id:
            row = self.conn.execute(
                "SELECT * FROM trade_journal WHERE client_order_id = ?",
                (str(client_order_id),),
            ).fetchone()
            if row is not None:
                return dict(row)
        if order_id:
            row = self.conn.execute(
                "SELECT * FROM trade_journal WHERE order_id = ? ORDER BY id DESC LIMIT 1",
                (str(order_id),),
            ).fetchone()
            if row is not None:
                return dict(row)
        return None

    def apply_order_confirmation(
        self,
        *,
        client_order_id: str | None = None,
        order_id: str | None = None,
        status: str,
        filled_quantity: str | None = None,
        est_fee_usd: str | None = None,
    ) -> int:
        with self.conn:
            existing = self.get_trade_by_identifier(
                client_order_id=client_order_id,
                order_id=order_id,
            )
            if existing is None:
                return 0

            old_status = str(existing["status"] or "")
            new_status = str(status or old_status)
            was_executed = existing["fully_executed_at"] is not None
            merged_fill = _merge_filled_quantity(existing["filled_quantity"], filled_quantity)
            final_oid = str(order_id or existing["order_id"] or "")
            final_fee = str(est_fee_usd) if est_fee_usd is not None else str(existing["est_fee_usd"])

            if was_executed:
                if new_status.strip().upper() != "FILLED":
                    final_rationale = (
                        f"{existing['rationale']} | LATE_STATUS_IGNORED: {new_status} @ {utc_now_iso()}"
                    )[:500]
                else:
                    final_rationale = str(existing["rationale"])
                self.conn.execute(
                    """
                    UPDATE trade_journal
                    SET order_id = ?, status = 'FILLED', filled_quantity = ?, est_fee_usd = ?, rationale = ?
                    WHERE id = ?
                    """,
                    (final_oid, merged_fill, final_fee, final_rationale, existing["id"]),
                )
                return 0

            if new_status.strip().upper() == "ERROR" and old_status.upper() in _CONFIRMED_JOURNAL_STATUSES:
                return 0

            self.conn.execute(
                """
                UPDATE trade_journal
                SET order_id = ?, status = ?, filled_quantity = ?, est_fee_usd = ?
                WHERE id = ?
                """,
                (final_oid, new_status, merged_fill, final_fee, existing["id"]),
            )
            if is_fully_executed_trade(
                dry_run=existing["dry_run"],
                status=new_status,
                quantity=existing["quantity"],
                filled_quantity=merged_fill,
            ):
                cur = self.conn.execute(
                    """
                    UPDATE trade_journal
                    SET fully_executed_at = ?, fully_executed_origin = 'live'
                    WHERE id = ? AND fully_executed_at IS NULL
                    """,
                    (utc_now_iso(), existing["id"]),
                )
                return int(cur.rowcount)
            return 0

    def update_trade_status_by_order_id(self, order_id: str, status: str) -> int:
        if not order_id:
            return 0
        with self.conn:
            cur = self.conn.execute(
                "UPDATE trade_journal SET status = ? WHERE order_id = ? AND fully_executed_at IS NULL",
                (status, str(order_id)),
            )
        return int(cur.rowcount)

    def get_trade_journal(self, limit: int = 50) -> list[dict[str, Any]]:
        rows = self.conn.execute(
            "SELECT * FROM trade_journal ORDER BY id DESC LIMIT ?", (limit,)
        ).fetchall()
        return [dict(r) for r in rows]

    @staticmethod
    def execution_key_for_fill(fill: dict[str, Any]) -> str:
        oid = fill.get("order_id")
        if oid is not None and str(oid).strip() != "":
            return f"oid:{str(oid).strip()}"
        fid = fill.get("id")
        if fid is not None and str(fid).strip() != "":
            return f"id:{str(fid).strip()}"
        raw = f"{fill.get('market_id')}|{fill.get('side')}|{fill.get('outcome')}|{fill.get('filled_at')}|{fill.get('quantity')}|{fill.get('price')}"
        return f"hash:{hash_text(raw)}"

    @staticmethod
    def _parse_utc(ts_str: str) -> datetime:
        dt = datetime.fromisoformat(str(ts_str).replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)

    def get_known_execution_keys(self) -> set[str]:
        rows = self.conn.execute("SELECT execution_key FROM trade_executions").fetchall()
        return {str(r["execution_key"]) for r in rows}

    def get_unmatched_execution_order_ids(self, limit: int = 100) -> list[str]:
        rows = self.conn.execute(
            """
            SELECT DISTINCT order_id
            FROM trade_executions
            WHERE attribution_status != 'matched' AND order_id != ''
            ORDER BY id DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()
        return [str(r["order_id"]) for r in rows]

    def _resolve_parent_attribution(
        self,
        *,
        fill_oid: str,
        raw_parent_oid: Any,
        child_coid: str,
    ) -> tuple[str, str, str, sqlite3.Row | None]:
        parent_oid = str(raw_parent_oid) if raw_parent_oid not in (None, "") else ""
        parent_coid = ""

        if ":p" in child_coid:
            prefix, suffix = child_coid.split(":p", 1)
            parent_coid = prefix
            if not parent_oid and "_" in suffix:
                cand_oid = suffix.split("_", 1)[0]
                if cand_oid.isdigit():
                    parent_oid = cand_oid

        jrow = None
        if parent_coid:
            jrow = self.conn.execute(
                "SELECT * FROM trade_journal WHERE client_order_id = ?",
                (parent_coid,),
            ).fetchone()
        if jrow is None and parent_oid:
            jrow = self.conn.execute(
                "SELECT * FROM trade_journal WHERE order_id = ? ORDER BY id DESC LIMIT 1",
                (parent_oid,),
            ).fetchone()
        if jrow is None and not parent_oid and not parent_coid:
            if child_coid:
                jrow = self.conn.execute(
                    "SELECT * FROM trade_journal WHERE client_order_id = ?",
                    (child_coid,),
                ).fetchone()
            if jrow is None and fill_oid:
                jrow = self.conn.execute(
                    "SELECT * FROM trade_journal WHERE order_id = ? ORDER BY id DESC LIMIT 1",
                    (fill_oid,),
                ).fetchone()
            if jrow is not None:
                parent_oid = str(jrow["order_id"] or fill_oid)
                parent_coid = str(jrow["client_order_id"] or child_coid)

        if jrow is not None:
            attribution_status = "matched"
            if not parent_coid:
                parent_coid = str(jrow["client_order_id"] or "")
            if not parent_oid:
                parent_oid = str(jrow["order_id"] or "")
        elif parent_oid or parent_coid:
            attribution_status = "unmatched_parent"
        else:
            attribution_status = "unmatched"

        return parent_oid, parent_coid, attribution_status, jrow

    def get_trade_executions(
        self, *, parent_order_id: str | None = None, limit: int = 200
    ) -> list[dict[str, Any]]:
        if parent_order_id is not None:
            rows = self.conn.execute(
                "SELECT * FROM trade_executions WHERE parent_order_id = ? ORDER BY filled_at ASC, id ASC LIMIT ?",
                (str(parent_order_id), limit),
            ).fetchall()
        else:
            rows = self.conn.execute(
                "SELECT * FROM trade_executions ORDER BY filled_at DESC, id DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [dict(r) for r in rows]

    def get_sync_state(self, key: str) -> dict[str, Any] | None:
        row = self.conn.execute("SELECT key, value, updated_at FROM sync_state WHERE key = ?", (key,)).fetchone()
        if row is None:
            return None
        out = dict(row)
        try:
            out["parsed"] = json.loads(out["value"])
        except Exception:
            out["parsed"] = None
        return out

    def sync_executions_batch(
        self,
        fills: list[dict[str, Any]],
        order_details_by_id: dict[str, dict[str, Any]],
        *,
        count_since_utc: str | None = None,
        sync_meta: dict[str, Any] | None = None,
        before_commit_hook: Any | None = None,
    ) -> dict[str, int]:
        """Atomically import deduplicated API fills, link parents, and update journal/execution counters."""
        now_iso = utc_now_iso()
        cutoff_dt = self._parse_utc(count_since_utc) if count_since_utc else None
        details_map = {str(k): v for k, v in order_details_by_id.items() if isinstance(v, dict)}

        new_executions = 0
        duplicate_skipped = 0
        attributions_repaired = 0
        journal_updates = 0
        fully_executed_delta = 0
        affected_journal_ids: set[int] = set()

        with self.conn:
            for fill in fills:
                exec_key = self.execution_key_for_fill(fill)
                fill_oid = str(fill.get("order_id") or fill.get("id") or "")
                ord_detail = details_map.get(fill_oid) or {}
                child_coid = str(ord_detail.get("client_order_id") or fill.get("client_order_id") or "")
                raw_parent_oid = ord_detail.get("parent_order_id")
                if raw_parent_oid is None:
                    raw_parent_oid = fill.get("parent_order_id")

                parent_oid, parent_coid, attribution_status, jrow = self._resolve_parent_attribution(
                    fill_oid=fill_oid,
                    raw_parent_oid=raw_parent_oid,
                    child_coid=child_coid,
                )

                qty_str = str(fill.get("quantity") if fill.get("quantity") is not None else "0")
                px_str = str(fill.get("price") if fill.get("price") is not None else "0")
                notional_val = fill.get("notional")
                if notional_val is None:
                    notional_str = str((to_decimal(px_str) * to_decimal(qty_str)).quantize(Decimal("0.01")))
                else:
                    notional_str = str(notional_val)
                fee_val = fill.get("fee")
                fee_str = str(fee_val) if fee_val is not None else "0"
                filled_at = str(fill.get("filled_at") or fill.get("created_at") or now_iso)

                cur = self.conn.execute(
                    """
                    INSERT OR IGNORE INTO trade_executions (
                        execution_key, order_id, parent_order_id, parent_client_order_id,
                        child_client_order_id, market_id, side, outcome, price, quantity,
                        notional_usd, fee_usd, status, filled_at, created_at,
                        attribution_status, imported_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        exec_key,
                        fill_oid,
                        parent_oid or None,
                        parent_coid or None,
                        child_coid or None,
                        str(fill.get("market_id") or ""),
                        str(fill.get("side") or ""),
                        str(fill.get("outcome") or ""),
                        px_str,
                        qty_str,
                        notional_str,
                        fee_str,
                        str(fill.get("status") or "FILLED"),
                        filled_at,
                        str(fill.get("created_at") or ""),
                        attribution_status,
                        now_iso,
                    ),
                )
                if cur.rowcount == 1:
                    new_executions += 1
                    if jrow is not None:
                        affected_journal_ids.add(int(jrow["id"]))
                else:
                    duplicate_skipped += 1

            # Repair existing unmatched/partial-attribution rows once order details or parents arrive
            unmatched_rows = self.conn.execute(
                """
                SELECT id, order_id, parent_order_id, parent_client_order_id, child_client_order_id, attribution_status
                FROM trade_executions
                WHERE attribution_status != 'matched'
                ORDER BY id ASC
                """
            ).fetchall()
            for urow in unmatched_rows:
                u_oid = str(urow["order_id"] or "")
                ord_detail = details_map.get(u_oid) or {}
                new_child_coid = str(ord_detail.get("client_order_id") or urow["child_client_order_id"] or "")
                raw_poid = ord_detail.get("parent_order_id")
                if raw_poid is None:
                    raw_poid = urow["parent_order_id"]
                new_poid, new_pcoid, new_attr, new_jrow = self._resolve_parent_attribution(
                    fill_oid=u_oid,
                    raw_parent_oid=raw_poid,
                    child_coid=new_child_coid,
                )
                old_tuple = (
                    str(urow["parent_order_id"] or ""),
                    str(urow["parent_client_order_id"] or ""),
                    str(urow["child_client_order_id"] or ""),
                    str(urow["attribution_status"] or ""),
                )
                new_tuple = (new_poid, new_pcoid, new_child_coid, new_attr)
                if new_tuple != old_tuple and (
                    new_attr == "matched"
                    or (new_poid and not old_tuple[0])
                    or (new_pcoid and not old_tuple[1])
                    or (new_child_coid and not old_tuple[2])
                ):
                    self.conn.execute(
                        """
                        UPDATE trade_executions
                        SET parent_order_id = ?, parent_client_order_id = ?,
                            child_client_order_id = ?, attribution_status = ?
                        WHERE id = ?
                        """,
                        (
                            new_poid or None,
                            new_pcoid or None,
                            new_child_coid or None,
                            new_attr,
                            urow["id"],
                        ),
                    )
                    attributions_repaired += 1
                    if new_jrow is not None:
                        affected_journal_ids.add(int(new_jrow["id"]))

            for jid in sorted(affected_journal_ids):
                jrow = self.conn.execute(
                    "SELECT * FROM trade_journal WHERE id = ?", (jid,)
                ).fetchone()
                if jrow is None:
                    continue
                j_coid = str(jrow["client_order_id"] or "")
                j_oid = str(jrow["order_id"] or "")
                exec_rows = self.conn.execute(
                    """
                    SELECT quantity, fee_usd, filled_at
                    FROM trade_executions
                    WHERE attribution_status = 'matched'
                      AND (
                          (parent_client_order_id IS NOT NULL AND parent_client_order_id = ?)
                          OR (? != '' AND parent_order_id = ?)
                      )
                    ORDER BY filled_at ASC, id ASC
                    """,
                    (j_coid, j_oid, j_oid),
                ).fetchall()
                if not exec_rows:
                    continue

                confirmed_qty = sum((to_decimal(r["quantity"]) for r in exec_rows), Decimal("0"))
                confirmed_fee = sum((to_decimal(r["fee_usd"]) for r in exec_rows), Decimal("0"))
                latest_filled_at = max(str(r["filled_at"]) for r in exec_rows)

                req_qty = to_decimal(jrow["quantity"], "0")
                is_dry_run = bool(jrow["dry_run"])
                was_executed = jrow["fully_executed_at"] is not None
                merged_fill = _merge_filled_quantity(jrow["filled_quantity"], f"{confirmed_qty}")
                confirmed_dec = to_decimal(merged_fill, "0")

                parent_detail = details_map.get(j_oid) or {}
                parent_api_status = str(parent_detail.get("status") or "").strip().upper()
                old_status = str(jrow["status"] or "")

                if was_executed:
                    final_status = "FILLED"
                elif not is_dry_run and req_qty > Decimal("0") and confirmed_dec >= req_qty:
                    final_status = "FILLED"
                elif parent_api_status == "CANCELLED":
                    final_status = "CANCELLED"
                elif old_status.strip().upper() == "CANCELLED":
                    final_status = "CANCELLED"
                elif confirmed_dec > Decimal("0"):
                    final_status = "PARTIALLY_FILLED"
                else:
                    final_status = old_status

                fee_out = f"{confirmed_fee}"
                if (
                    merged_fill != jrow["filled_quantity"]
                    or fee_out != str(jrow["est_fee_usd"])
                    or final_status != old_status
                ):
                    self.conn.execute(
                        """
                        UPDATE trade_journal
                        SET status = ?, filled_quantity = ?, est_fee_usd = ?
                        WHERE id = ?
                        """,
                        (final_status, merged_fill, fee_out, jid),
                    )
                    journal_updates += 1

                if is_fully_executed_trade(
                    dry_run=is_dry_run,
                    status=final_status,
                    quantity=req_qty,
                    filled_quantity=merged_fill,
                ):
                    is_historical = bool(cutoff_dt and self._parse_utc(latest_filled_at) < cutoff_dt)
                    origin = "historical_import" if is_historical else "fill_sync"
                    cur_exec = self.conn.execute(
                        """
                        UPDATE trade_journal
                        SET fully_executed_at = ?, fully_executed_origin = ?
                        WHERE id = ? AND fully_executed_at IS NULL
                        """,
                        (latest_filled_at, origin, jid),
                    )
                    if cur_exec.rowcount == 1 and not is_historical:
                        fully_executed_delta += 1

            state_payload = {
                **(sync_meta or {}),
                "last_sync_utc": now_iso,
                "new_executions": new_executions,
                "duplicate_skipped": duplicate_skipped,
                "attributions_repaired": attributions_repaired,
                "journal_updates": journal_updates,
                "fully_executed_delta": fully_executed_delta,
            }
            self.conn.execute(
                """
                INSERT INTO sync_state (key, value, updated_at)
                VALUES ('api_fill_sync', ?, ?)
                ON CONFLICT(key) DO UPDATE SET value = excluded.value, updated_at = excluded.updated_at
                """,
                (json.dumps(state_payload, sort_keys=True), now_iso),
            )

            if before_commit_hook is not None:
                before_commit_hook()

        return {
            "new_executions": new_executions,
            "duplicate_skipped": duplicate_skipped,
            "attributions_repaired": attributions_repaired,
            "journal_updates": journal_updates,
            "fully_executed_delta": fully_executed_delta,
        }

    # ── Equity & drawdown ──────────────────────────────────────────────

    def record_equity_snapshot(self, snap: dict[str, Any]) -> None:
        self.conn.execute(
            """
            INSERT OR REPLACE INTO equity_snapshots (
                ts, cash_usd, positions_value_usd, equity_usd, deployed_pct,
                unrealized_pnl_usd, realized_pnl_usd, open_positions_count,
                circuit_breaker_active
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                snap.get("ts") or utc_now_iso(),
                str(snap["cash_usd"]),
                str(snap["positions_value_usd"]),
                str(snap["equity_usd"]),
                str(snap["deployed_pct"]),
                str(snap["unrealized_pnl_usd"]),
                str(snap["realized_pnl_usd"]),
                int(snap["open_positions_count"]),
                1 if snap.get("circuit_breaker_active") else 0,
            ),
        )
        self.conn.commit()

    def get_24h_drawdown(self, current_equity: Decimal) -> Decimal:
        cutoff = (datetime.now(timezone.utc) - timedelta(hours=24)).isoformat()
        rows = self.conn.execute(
            "SELECT equity_usd FROM equity_snapshots WHERE ts >= ?", (cutoff,)
        ).fetchall()
        if not rows:
            return Decimal("0")
        peak = max([Decimal(str(r["equity_usd"])) for r in rows] + [current_equity])
        if peak <= Decimal("0"):
            return Decimal("0")
        return (current_equity - peak) / peak

    def get_max_drawdown_pct(self) -> Decimal:
        rows = self.conn.execute(
            "SELECT equity_usd FROM equity_snapshots ORDER BY ts ASC"
        ).fetchall()
        if not rows:
            return Decimal("0")
        peak = Decimal("0")
        max_dd = Decimal("0")
        for r in rows:
            eq = Decimal(str(r["equity_usd"]))
            if eq > peak:
                peak = eq
            if peak > Decimal("0"):
                dd = (eq - peak) / peak
                if dd < max_dd:
                    max_dd = dd
        return max_dd

    def get_first_equity_snapshot(self) -> dict[str, Any] | None:
        row = self.conn.execute(
            "SELECT * FROM equity_snapshots ORDER BY ts ASC, rowid ASC LIMIT 1"
        ).fetchone()
        return dict(row) if row else None

    def get_latest_equity_snapshot(self) -> dict[str, Any] | None:
        row = self.conn.execute(
            "SELECT * FROM equity_snapshots ORDER BY ts DESC, rowid DESC LIMIT 1"
        ).fetchone()
        return dict(row) if row else None

    def get_recent_equity_snapshots(self, limit: int = 500) -> list[dict[str, Any]]:
        rows = self.conn.execute(
            "SELECT * FROM equity_snapshots ORDER BY ts DESC, rowid DESC LIMIT ?",
            (limit,),
        ).fetchall()
        return [dict(r) for r in reversed(rows)]

    def get_equity_snapshots(self, limit: int = 500) -> list[dict[str, Any]]:
        return self.get_recent_equity_snapshots(limit=limit)

    # ── Run logs ───────────────────────────────────────────────────────

    def record_run(self, run: dict[str, Any]) -> None:
        self.conn.execute(
            """
            INSERT INTO run_logs (
                ts, dry_run, markets_scanned, candidates_found, llm_calls,
                trades_attempted, trades_executed, errors_json, duration_sec
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                run.get("ts") or utc_now_iso(),
                1 if run.get("dry_run") else 0,
                int(run["markets_scanned"]),
                int(run["candidates_found"]),
                int(run["llm_calls"]),
                int(run["trades_attempted"]),
                int(run["trades_executed"]),
                json.dumps(run.get("errors", []), ensure_ascii=False),
                float(run["duration_sec"]),
            ),
        )
        self.conn.commit()

    def get_recent_runs(self, limit: int = 20) -> list[dict[str, Any]]:
        rows = self.conn.execute(
            "SELECT * FROM run_logs ORDER BY id DESC LIMIT ?", (limit,)
        ).fetchall()
        out: list[dict[str, Any]] = []
        for r in rows:
            d = dict(r)
            try:
                d["errors"] = json.loads(d.pop("errors_json"))
            except Exception:
                d["errors"] = []
            out.append(d)
        return out

    def count_forecasts_total(self) -> int:
        row = self.conn.execute("SELECT COUNT(*) AS c FROM forecasts").fetchone()
        return int(row["c"]) if row else 0
