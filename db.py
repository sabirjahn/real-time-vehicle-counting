"""SQLite storage + aggregation helpers for vehicle crossings."""

import sqlite3
from datetime import datetime, date

import config


def get_conn():
    conn = sqlite3.connect(config.DB_PATH, timeout=30, check_same_thread=False)
    conn.execute("PRAGMA journal_mode=WAL;")  # concurrent worker-write / app-read
    return conn


def init_db():
    conn = get_conn()
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS crossings (
            id        INTEGER PRIMARY KEY AUTOINCREMENT,
            ts        TEXT NOT NULL,           -- ISO timestamp
            day       TEXT NOT NULL,           -- YYYY-MM-DD
            hour      INTEGER NOT NULL,        -- 0..23
            class_name TEXT NOT NULL,
            direction TEXT NOT NULL,           -- 'down' | 'up'
            track_id  INTEGER
        )
        """
    )
    conn.execute("CREATE INDEX IF NOT EXISTS idx_day ON crossings(day);")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_class ON crossings(class_name);")
    conn.commit()
    conn.close()


def record_crossing(class_name, direction, track_id, conn=None):
    now = datetime.now()
    class_name = config.display_class_name(class_name)
    own = conn is None
    if own:
        conn = get_conn()
    conn.execute(
        "INSERT INTO crossings (ts, day, hour, class_name, direction, track_id) "
        "VALUES (?, ?, ?, ?, ?, ?)",
        (now.isoformat(timespec="seconds"), now.strftime("%Y-%m-%d"),
         now.hour, class_name, direction, track_id),
    )
    conn.commit()
    if own:
        conn.close()


# ----------------------- aggregation queries -----------------------

def _merge_class_counts(rows):
    totals = {}
    for class_name, count in rows:
        label = config.display_class_name(class_name)
        totals[label] = totals.get(label, 0) + count
    return totals


def _merge_breakdown(rows, key_index):
    totals = {}
    for row in rows:
        key = row[key_index]
        label = config.display_class_name(row[key_index + 1])
        count = row[key_index + 2]
        totals[(key, label)] = totals.get((key, label), 0) + count
    return [(key, label, count) for (key, label), count in sorted(totals.items())]

def totals_by_class(day=None):
    conn = get_conn()
    if day:
        rows = conn.execute(
            "SELECT class_name, COUNT(*) FROM crossings WHERE day=? GROUP BY class_name",
            (day,),
        ).fetchall()
    else:
        rows = conn.execute(
            "SELECT class_name, COUNT(*) FROM crossings GROUP BY class_name"
        ).fetchall()
    conn.close()
    return _merge_class_counts(rows)


def hourly_breakdown(day=None):
    """Returns list of (hour, class_name, count)."""
    day = day or date.today().isoformat()
    conn = get_conn()
    rows = conn.execute(
        "SELECT hour, class_name, COUNT(*) FROM crossings WHERE day=? "
        "GROUP BY hour, class_name ORDER BY hour",
        (day,),
    ).fetchall()
    conn.close()
    return _merge_breakdown(rows, 0)


def daily_breakdown(limit_days=14):
    """Returns list of (day, class_name, count) for the last N days."""
    conn = get_conn()
    rows = conn.execute(
        "SELECT day, class_name, COUNT(*) FROM crossings "
        "WHERE day >= date('now', ?) GROUP BY day, class_name ORDER BY day",
        (f"-{limit_days} day",),
    ).fetchall()
    conn.close()
    return _merge_breakdown(rows, 0)


def recent_events(limit=20):
    conn = get_conn()
    rows = conn.execute(
        "SELECT ts, class_name, direction FROM crossings ORDER BY id DESC LIMIT ?",
        (limit,),
    ).fetchall()
    conn.close()
    return [(ts, config.display_class_name(class_name), direction)
            for ts, class_name, direction in rows]


def reset_db():
    conn = get_conn()
    conn.execute("DELETE FROM crossings;")
    conn.commit()
    conn.close()
