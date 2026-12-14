"""SQLite persistence for CogniTone AI analysis history and saved audio clips."""

from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3
from typing import Any, Dict, List, Optional


ROOT_DIR = Path(__file__).resolve().parent.parent
DB_PATH = ROOT_DIR / "artifacts" / "cognitone.db"


def _connect() -> sqlite3.Connection:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(DB_PATH))
    conn.row_factory = sqlite3.Row
    return conn


def init_db() -> None:
    with _connect() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS analyses (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                source_type TEXT NOT NULL,
                filename TEXT NOT NULL,
                transcript TEXT NOT NULL,
                mode TEXT NOT NULL,
                predicted_emotion TEXT NOT NULL,
                confidence REAL NOT NULL,
                audio_pct REAL NOT NULL,
                text_pct REAL NOT NULL,
                face_pct REAL NOT NULL DEFAULT 0.0,
                agreement_pct REAL NOT NULL,
                valence REAL NOT NULL,
                arousal REAL NOT NULL,
                cognitive_state TEXT NOT NULL,
                audio_path TEXT NOT NULL DEFAULT '',
                payload_json TEXT NOT NULL
            )
            """
        )
        cols = {r[1] for r in conn.execute("PRAGMA table_info(analyses)").fetchall()}
        if "audio_path" not in cols:
            conn.execute("ALTER TABLE analyses ADD COLUMN audio_path TEXT NOT NULL DEFAULT ''")
        if "face_pct" not in cols:
            conn.execute("ALTER TABLE analyses ADD COLUMN face_pct REAL NOT NULL DEFAULT 0.0")
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS speaker_profiles (
                id INTEGER PRIMARY KEY CHECK (id = 1),
                updated_at TEXT NOT NULL,
                f0_mean_hz REAL NOT NULL,
                log_rms REAL NOT NULL,
                centroid_hz REAL NOT NULL
            )
            """
        )
        conn.commit()


def save_analysis(
    source_type: str,
    filename: str,
    result: Dict[str, Any],
    audio_path: str = "",
) -> int:
    init_db()
    now_iso = datetime.now(timezone.utc).isoformat()
    mod = result["modality_contribution"]
    cog = result["cognitive_profile"]
    with _connect() as conn:
        cur = conn.execute(
            """
            INSERT INTO analyses (
                created_at, source_type, filename, transcript, mode,
                predicted_emotion, confidence, audio_pct, text_pct, face_pct,
                agreement_pct, valence, arousal, cognitive_state, audio_path, payload_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                now_iso,
                source_type,
                filename,
                result.get("transcript", ""),
                result["mode"],
                result["predicted_emotion"],
                float(result["confidence"]),
                float(mod["audio_pct"]),
                float(mod["text_pct"]),
                float(mod.get("face_pct", 0.0)),
                float(mod["agreement_pct"]),
                float(cog["valence"]),
                float(cog["arousal"]),
                cog["cognitive_state"],
                audio_path,
                json.dumps(result),
            ),
        )
        conn.commit()
        return int(cur.lastrowid)


def update_audio_path(record_id: int, audio_path: str) -> None:
    init_db()
    with _connect() as conn:
        conn.execute("UPDATE analyses SET audio_path = ? WHERE id = ?", (audio_path, record_id))
        conn.commit()


def get_analysis(record_id: int) -> Optional[Dict[str, Any]]:
    init_db()
    with _connect() as conn:
        row = conn.execute("SELECT * FROM analyses WHERE id = ?", (record_id,)).fetchone()
    if row is None:
        return None
    item = dict(row)
    item["payload"] = json.loads(item.pop("payload_json"))
    return item


def list_analyses(limit: int = 50) -> List[Dict[str, Any]]:
    init_db()
    with _connect() as conn:
        rows = conn.execute(
            """
            SELECT id, created_at, source_type, filename, transcript, mode,
                   predicted_emotion, confidence, audio_pct, text_pct, face_pct,
                   agreement_pct, valence, arousal, cognitive_state, audio_path, payload_json
            FROM analyses
            ORDER BY id DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()
    items = []
    for r in rows:
        item = dict(r)
        item["payload"] = json.loads(item.pop("payload_json"))
        item["has_audio"] = bool(item.get("audio_path"))
        items.append(item)
    return items


def delete_analysis(record_id: int) -> bool:
    init_db()
    row = get_analysis(record_id)
    if row and row.get("audio_path"):
        p = Path(row["audio_path"])
        # Only delete files inside artifacts/uploads
        if p.exists() and "uploads" in p.parts:
            p.unlink(missing_ok=True)
    with _connect() as conn:
        cur = conn.execute("DELETE FROM analyses WHERE id = ?", (record_id,))
        conn.commit()
        return cur.rowcount > 0


def save_speaker_baseline(f0_mean_hz: float, log_rms: float, centroid_hz: float) -> Dict[str, Any]:
    init_db()
    now_iso = datetime.now(timezone.utc).isoformat()
    with _connect() as conn:
        conn.execute(
            """
            INSERT INTO speaker_profiles (id, updated_at, f0_mean_hz, log_rms, centroid_hz)
            VALUES (1, ?, ?, ?, ?)
            ON CONFLICT(id) DO UPDATE SET
                updated_at=excluded.updated_at,
                f0_mean_hz=excluded.f0_mean_hz,
                log_rms=excluded.log_rms,
                centroid_hz=excluded.centroid_hz
            """,
            (now_iso, float(f0_mean_hz), float(log_rms), float(centroid_hz)),
        )
        conn.commit()
    return {
        "calibrated": True,
        "updated_at": now_iso,
        "f0_mean_hz": float(f0_mean_hz),
        "log_rms": float(log_rms),
        "centroid_hz": float(centroid_hz),
    }


def get_speaker_baseline() -> Optional[Dict[str, Any]]:
    init_db()
    with _connect() as conn:
        row = conn.execute("SELECT updated_at, f0_mean_hz, log_rms, centroid_hz FROM speaker_profiles WHERE id = 1").fetchone()
    if row is None:
        return None
    d = dict(row)
    d["calibrated"] = True
    return d


def clear_speaker_baseline() -> None:
    init_db()
    with _connect() as conn:
        conn.execute("DELETE FROM speaker_profiles WHERE id = 1")
        conn.commit()
