"""
Database for user-submitted riven price checks (right-click OCR flow).

Separate from backup.db — this collects user valuations alongside
OCR-parsed riven data for future model improvement.
"""

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

PROJECT_DIR = Path(__file__).parent.parent
DB_PATH = PROJECT_DIR / "data" / "user_collected.db"


def _connect() -> sqlite3.Connection:
    """Get a connection to the collected database."""
    DB_PATH.parent.mkdir(exist_ok=True)
    conn = sqlite3.connect(str(DB_PATH))
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    """Create tables if they don't exist."""
    conn = _connect()
    conn.execute("""
        CREATE TABLE IF NOT EXISTS submissions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id TEXT NOT NULL,
            username TEXT NOT NULL,
            weapon TEXT,
            pos1_name TEXT,
            pos1_val REAL,
            pos2_name TEXT,
            pos2_val REAL,
            pos3_name TEXT,
            pos3_val REAL,
            neg_name TEXT,
            neg_val REAL,
            rolls INTEGER,
            rank INTEGER,
            user_valuation TEXT NOT NULL,
            image_url TEXT,
            ocr_raw TEXT,
            ocr_confidence REAL,
            needs_review INTEGER DEFAULT 0,
            review_reasons TEXT,
            server_id TEXT,
            channel_id TEXT,
            created_at TEXT NOT NULL
        )
    """)

    # Migrations — add columns that may not exist in older DBs
    migrations = [
        "ALTER TABLE submissions ADD COLUMN corrections_raw TEXT",
        "ALTER TABLE submissions ADD COLUMN confidence_score REAL",
    ]
    for sql in migrations:
        try:
            conn.execute(sql)
        except sqlite3.OperationalError:
            pass  # column already exists

    # ── Price check log table ──
    conn.execute("""
        CREATE TABLE IF NOT EXISTS price_checks (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            source TEXT NOT NULL,
            weapon TEXT,
            pos1_name TEXT,
            pos1_val REAL,
            pos2_name TEXT,
            pos2_val REAL,
            pos3_name TEXT,
            pos3_val REAL,
            neg_name TEXT,
            neg_val REAL,
            rolls INTEGER,
            rank INTEGER,
            predicted_price INTEGER,
            confidence_low INTEGER,
            confidence_high INTEGER,
            via TEXT,
            wfm_listed_price INTEGER,
            wfm_seller TEXT,
            created_at TEXT NOT NULL
        )
    """)

    conn.commit()
    conn.close()


def insert_submission(
    user_id: str,
    username: str,
    user_valuation: str,
    ocr_result: Optional[dict] = None,
    image_url: Optional[str] = None,
    server_id: Optional[str] = None,
    channel_id: Optional[str] = None,
    corrections_raw: Optional[str] = None,
) -> int:
    """Insert a user submission. Returns the new row ID.

    Args:
        user_id: Discord user ID
        username: Discord username
        user_valuation: What the user typed (e.g. "trash", "trash+150", "4500")
        ocr_result: Output from ocr.process_riven_image() or None if OCR failed
        image_url: Discord CDN URL of the riven image
        server_id: Discord server/guild ID
        channel_id: Discord channel ID
        corrections_raw: User's corrections text (key=value format), or None
    """
    conn = _connect()

    weapon = None
    pos1_name = pos1_val = pos2_name = pos2_val = None
    pos3_name = pos3_val = neg_name = neg_val = None
    rolls = rank = None
    ocr_raw = ocr_confidence = None
    needs_review = 1
    review_reasons = "OCR not run"

    if ocr_result and "error" not in ocr_result:
        weapon = ocr_result.get("weapon")
        positives = ocr_result.get("positives", [])
        negative = ocr_result.get("negative")

        for i, p in enumerate(positives[:3]):
            if i == 0:
                pos1_name, pos1_val = p.get("api_name"), p.get("value")
            elif i == 1:
                pos2_name, pos2_val = p.get("api_name"), p.get("value")
            elif i == 2:
                pos3_name, pos3_val = p.get("api_name"), p.get("value")

        if negative:
            neg_name = negative.get("api_name")
            neg_val = negative.get("value")

        rolls = ocr_result.get("rolls")
        rank = ocr_result.get("mr")
        ocr_raw = json.dumps(ocr_result.get("ocr_raw_lines", []))
        ocr_confidence = ocr_result.get("avg_confidence")
        confidence_score = ocr_result.get("confidence_score")
        needs_review = 1 if ocr_result.get("needs_review") else 0
        review_reasons = ", ".join(ocr_result.get("review_reasons", [])) or None

    conn.execute(
        """
        INSERT INTO submissions (
            user_id, username, weapon,
            pos1_name, pos1_val, pos2_name, pos2_val, pos3_name, pos3_val,
            neg_name, neg_val, rolls, rank,
            user_valuation, image_url,
            ocr_raw, ocr_confidence, needs_review, review_reasons,
            server_id, channel_id, created_at, corrections_raw, confidence_score
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            user_id, username, weapon,
            pos1_name, pos1_val, pos2_name, pos2_val, pos3_name, pos3_val,
            neg_name, neg_val, rolls, rank,
            user_valuation, image_url,
            ocr_raw, ocr_confidence, needs_review, review_reasons,
            server_id, channel_id, datetime.now(timezone.utc).isoformat(), corrections_raw,
            confidence_score,
        ),
    )
    conn.commit()
    row_id = conn.execute("SELECT last_insert_rowid()").fetchone()[0]
    conn.close()
    return row_id


def insert_price_check(
    source: str,
    price_result: dict,
    weapon: str = None,
    pos_entries: list = None,
    neg_entry: dict = None,
    rolls: int = 0,
    rank: int = 8,
    wfm_listed_price: int = None,
    wfm_seller: str = None,
):
    """Log a price check result. Fire-and-forget — errors are silent.

    Args:
        source: "image", "wfm", or "beta_test"
        price_result: dict from predict_price() — {price, confidence_low, confidence_high, via}
        weapon: API weapon_url_name
        pos_entries: List of {api_name, value} dicts
        neg_entry: {api_name, value} or None
        rolls: Roll count
        rank: Mod rank
        wfm_listed_price: WFM buyout/starting price (wfm only)
        wfm_seller: WFM seller ingame name (wfm only)
    """
    try:
        conn = _connect()

        pos1_name = pos1_val = pos2_name = pos2_val = None
        pos3_name = pos3_val = neg_name = neg_val = None

        if pos_entries:
            for i, p in enumerate(pos_entries[:3]):
                if i == 0:
                    pos1_name, pos1_val = p.get("api_name"), p.get("value")
                elif i == 1:
                    pos2_name, pos2_val = p.get("api_name"), p.get("value")
                elif i == 2:
                    pos3_name, pos3_val = p.get("api_name"), p.get("value")

        if neg_entry:
            neg_name = neg_entry.get("api_name")
            neg_val = neg_entry.get("value")

        conn.execute(
            """
            INSERT INTO price_checks (
                source, weapon,
                pos1_name, pos1_val, pos2_name, pos2_val, pos3_name, pos3_val,
                neg_name, neg_val, rolls, rank,
                predicted_price, confidence_low, confidence_high, via,
                wfm_listed_price, wfm_seller,
                created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                source, weapon,
                pos1_name, pos1_val, pos2_name, pos2_val, pos3_name, pos3_val,
                neg_name, neg_val, rolls, rank,
                price_result.get("price"),
                price_result.get("confidence_low"),
                price_result.get("confidence_high"),
                price_result.get("via"),
                wfm_listed_price, wfm_seller,
                datetime.now(timezone.utc).isoformat(),
            ),
        )
        conn.commit()
        conn.close()
    except Exception:
        pass  # never crash the bot over a log write


def get_user_stats(user_id: str) -> dict:
    """Get submission stats for a user."""
    conn = _connect()
    total = conn.execute(
        "SELECT COUNT(*) FROM submissions WHERE user_id = ?", (user_id,)
    ).fetchone()[0]
    reviewed = conn.execute(
        "SELECT COUNT(*) FROM submissions WHERE user_id = ? AND needs_review = 1",
        (user_id,),
    ).fetchone()[0]
    conn.close()
    return {"total": total, "needs_review": reviewed}


def get_global_stats() -> dict:
    """Get aggregate stats across all users."""
    conn = _connect()
    total = conn.execute("SELECT COUNT(*) FROM submissions").fetchone()[0]
    reviewed = conn.execute(
        "SELECT COUNT(*) FROM submissions WHERE needs_review = 1"
    ).fetchone()[0]
    unique_users = conn.execute(
        "SELECT COUNT(DISTINCT user_id) FROM submissions"
    ).fetchone()[0]
    conn.close()
    return {"total": total, "needs_review": reviewed, "unique_users": unique_users}
