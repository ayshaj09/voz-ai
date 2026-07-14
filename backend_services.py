"""
backend_services.py

Local, zero-paid-dependency backend for the restaurant voice agent.

Provides:
  - SQLite persistence for `customers` and `order_history`
  - Customer profile lookups + order-frequency analytics (recommender hook)
  - Local, offline geofencing (Shapely Point-in-Polygon) for delivery-zone
    eligibility -- no Google Maps / paid geocoding API involved
  - A *free* (non-paid) OpenStreetMap Nominatim geocoder helper, used only to
    turn a spoken address into (lat, lon) so the local geofencer can run
  - Shared per-call state dataclasses (CallState / OrderItem) used as the
    AgentSession's generic `userdata` type

This module has NO dependency on livekit-agents, so it can be imported and
unit tested (see test_tools_mock.py) without installing the voice stack.
"""
from __future__ import annotations

import json
import logging
import math
import os
import sqlite3
import threading
import time
from collections import Counter
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Optional

import requests
from shapely.geometry import Point, Polygon

logger = logging.getLogger("backend_services")

DB_PATH = os.environ.get("RESTAURANT_DB_PATH", "restaurant.db")

# sqlite3 connections are cheap; this lock only serializes *writes* to avoid
# "database is locked" errors under WAL mode with concurrent agent sessions.
_write_lock = threading.Lock()


# ---------------------------------------------------------------------------
# Schema
# ---------------------------------------------------------------------------
SCHEMA = """
CREATE TABLE IF NOT EXISTS customers (
    phone_number   TEXT PRIMARY KEY,
    name           TEXT,
    address        TEXT,
    address_lat    REAL,
    address_lng    REAL,
    created_at     TEXT DEFAULT CURRENT_TIMESTAMP,
    updated_at     TEXT DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS order_history (
    order_id       INTEGER PRIMARY KEY AUTOINCREMENT,
    phone_number   TEXT NOT NULL,
    items_json     TEXT NOT NULL,       -- JSON array: [{"name": "...", "quantity": 2, "notes": "..."}]
    order_total    REAL NOT NULL DEFAULT 0.0,
    status         TEXT NOT NULL DEFAULT 'received',
    created_at     TEXT DEFAULT CURRENT_TIMESTAMP,
    updated_at     TEXT DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (phone_number) REFERENCES customers (phone_number)
);

CREATE INDEX IF NOT EXISTS idx_order_history_phone ON order_history (phone_number);

CREATE TABLE IF NOT EXISTS menu_items (
    item_id      INTEGER PRIMARY KEY AUTOINCREMENT,
    name         TEXT NOT NULL UNIQUE,
    category     TEXT NOT NULL,
    price        REAL NOT NULL,
    description  TEXT NOT NULL DEFAULT '',
    is_available INTEGER NOT NULL DEFAULT 1
);
"""


@contextmanager
def get_conn():
    conn = sqlite3.connect(DB_PATH, timeout=10, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA foreign_keys=ON;")
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def init_db() -> None:
    with get_conn() as conn:
        conn.executescript(SCHEMA)
        # CREATE TABLE IF NOT EXISTS won't retrofit columns onto a
        # restaurant.db created before `updated_at` existed, so add it
        # explicitly for any pre-existing installs (no-op on a fresh DB).
        existing_cols = {
            row["name"] for row in conn.execute("PRAGMA table_info(order_history)")
        }
        if "updated_at" not in existing_cols:
            conn.execute(
                "ALTER TABLE order_history ADD COLUMN updated_at TEXT DEFAULT CURRENT_TIMESTAMP"
            )
    seed_default_menu()
    logger.info("SQLite schema ready at %s", DB_PATH)


# ---------------------------------------------------------------------------
# Customer profile
# ---------------------------------------------------------------------------
def get_customer_profile(phone_number: str) -> Optional[dict]:
    with get_conn() as conn:
        row = conn.execute(
            "SELECT * FROM customers WHERE phone_number = ?", (phone_number,)
        ).fetchone()
        return dict(row) if row else None


def upsert_customer(
    phone_number: str,
    name: Optional[str] = None,
    address: Optional[str] = None,
    address_lat: Optional[float] = None,
    address_lng: Optional[float] = None,
) -> dict:
    existing = get_customer_profile(phone_number)
    with _write_lock, get_conn() as conn:
        if existing:
            conn.execute(
                """UPDATE customers SET
                       name = COALESCE(?, name),
                       address = COALESCE(?, address),
                       address_lat = COALESCE(?, address_lat),
                       address_lng = COALESCE(?, address_lng),
                       updated_at = CURRENT_TIMESTAMP
                   WHERE phone_number = ?""",
                (name, address, address_lat, address_lng, phone_number),
            )
        else:
            conn.execute(
                """INSERT INTO customers (phone_number, name, address, address_lat, address_lng)
                   VALUES (?, ?, ?, ?, ?)""",
                (phone_number, name, address, address_lat, address_lng),
            )
    return get_customer_profile(phone_number)


# ---------------------------------------------------------------------------
# Order history + frequency analytics (recommender hook)
# ---------------------------------------------------------------------------
def get_order_history(phone_number: str, limit: int = 50) -> list[dict]:
    with get_conn() as conn:
        rows = conn.execute(
            """SELECT order_id, items_json, order_total, status, created_at
               FROM order_history WHERE phone_number = ?
               ORDER BY order_id DESC LIMIT ?""",
            (phone_number, limit),
        ).fetchall()
    orders = []
    for row in rows:
        order = dict(row)
        try:
            order["items"] = json.loads(order.pop("items_json"))
        except (json.JSONDecodeError, TypeError):
            order["items"] = []
        orders.append(order)
    return orders


def record_order(phone_number: str, items: list[dict], order_total: float) -> int:
    """items: [{"name": str, "quantity": int, "notes": str}, ...]"""
    with _write_lock, get_conn() as conn:
        # order_history.phone_number has a FOREIGN KEY into customers, but a
        # caller can legitimately place an order before a full name/address
        # profile has been saved (e.g. pickup orders, or profile capture
        # happens later in the call). Ensure a minimal customer row exists
        # first so the FK constraint never blocks a valid order.
        conn.execute(
            "INSERT OR IGNORE INTO customers (phone_number) VALUES (?)",
            (phone_number,),
        )
        cur = conn.execute(
            """INSERT INTO order_history (phone_number, items_json, order_total, status)
               VALUES (?, ?, ?, 'received')""",
            (phone_number, json.dumps(items), order_total),
        )
        return cur.lastrowid


# ---------------------------------------------------------------------------
# Kitchen status pipeline
# ---------------------------------------------------------------------------
ORDER_STATUSES = ["received", "accepted", "in_progress", "shipped"]


def get_order_by_id(order_id: int) -> Optional[dict]:
    with get_conn() as conn:
        row = conn.execute(
            """SELECT oh.*, c.name AS customer_name, c.address AS customer_address
               FROM order_history oh
               LEFT JOIN customers c ON c.phone_number = oh.phone_number
               WHERE oh.order_id = ?""",
            (order_id,),
        ).fetchone()
    if not row:
        return None
    order = dict(row)
    try:
        order["items"] = json.loads(order.pop("items_json"))
    except (json.JSONDecodeError, TypeError):
        order["items"] = []
    return order


def update_order_status(order_id: int, status: str) -> Optional[dict]:
    """Validate + apply a kitchen status transition. Returns the updated
    order, or None if the order id doesn't exist or the status is invalid."""
    if status not in ORDER_STATUSES:
        return None
    with _write_lock, get_conn() as conn:
        cur = conn.execute(
            """UPDATE order_history SET status = ?, updated_at = CURRENT_TIMESTAMP
               WHERE order_id = ?""",
            (status, order_id),
        )
        if cur.rowcount == 0:
            return None
    return get_order_by_id(order_id)


def get_active_orders(limit: int = 50) -> list[dict]:
    """Every recent order (any status) for the kitchen display, most recent first."""
    with get_conn() as conn:
        rows = conn.execute(
            """SELECT oh.*, c.name AS customer_name, c.address AS customer_address
               FROM order_history oh
               LEFT JOIN customers c ON c.phone_number = oh.phone_number
               ORDER BY oh.order_id DESC LIMIT ?""",
            (limit,),
        ).fetchall()
    orders = []
    for row in rows:
        order = dict(row)
        try:
            order["items"] = json.loads(order.pop("items_json"))
        except (json.JSONDecodeError, TypeError):
            order["items"] = []
        orders.append(order)
    return orders


def get_last_order(phone_number: str) -> Optional[dict]:
    """
    The single most recent order for this caller (by created_at), used both
    for the "want your last order again?" recall hook and for answering
    "what's the status of my order?" without the caller needing to know
    their order id.
    """
    history = get_order_history(phone_number, limit=1)
    return history[0] if history else None


def get_favorite_item(phone_number: str) -> Optional[dict]:
    """
    Frequency-count analysis over ALL historical orders for a caller.

    Returns the single most-ordered menu item as:
        {"name": str, "order_count": int, "total_quantity": int}
    or None if the caller has no history. `order_count` = number of distinct
    past orders containing the item (used for "your usual" framing);
    `total_quantity` = sum of quantities across all orders.
    """
    history = get_order_history(phone_number)
    if not history:
        return None

    order_counter: Counter = Counter()
    quantity_counter: Counter = Counter()
    for order in history:
        seen_in_this_order = set()
        for item in order.get("items", []):
            name = str(item.get("name", "")).strip().lower()
            if not name:
                continue
            quantity_counter[name] += int(item.get("quantity", 1))
            if name not in seen_in_this_order:
                order_counter[name] += 1
                seen_in_this_order.add(name)

    if not order_counter:
        return None

    top_item, order_count = order_counter.most_common(1)[0]
    return {
        "name": top_item,
        "order_count": order_count,
        "total_quantity": quantity_counter[top_item],
    }


# ---------------------------------------------------------------------------
# Menu (testing/demo data) -- lets the agent validate item names and price
# orders against something real instead of inventing prices.
# ---------------------------------------------------------------------------
_DEFAULT_MENU = [
    # (name, category, price, description)
    ("Large Pepperoni Pizza", "Pizza", 14.99, "12-inch, mozzarella, pepperoni"),
    ("Veggie Supreme Pizza", "Pizza", 15.99, "Peppers, onions, mushrooms, black olives"),
    ("Margherita Pizza", "Pizza", 13.49, "Fresh mozzarella, basil, San Marzano tomato"),
    ("Garlic Bread", "Sides", 5.99, "Toasted with garlic butter and herbs"),
    ("Caesar Salad", "Sides", 7.49, "Romaine, parmesan, croutons, Caesar dressing"),
    ("Buffalo Wings (8pc)", "Sides", 9.99, "Choice of mild, hot, or BBQ sauce"),
    ("Coke", "Drinks", 2.49, "20oz bottle"),
    ("Sprite", "Drinks", 2.49, "20oz bottle"),
    ("Bottled Water", "Drinks", 1.99, ""),
    ("Chocolate Chip Cookie", "Desserts", 3.49, "Baked in-house"),
]


def seed_default_menu() -> None:
    """Populate menu_items with sample data the first time the DB is created.
    No-op if the table already has rows (so it's safe to call on every startup)."""
    with _write_lock, get_conn() as conn:
        existing = conn.execute("SELECT COUNT(*) AS c FROM menu_items").fetchone()["c"]
        if existing > 0:
            return
        conn.executemany(
            "INSERT INTO menu_items (name, category, price, description) VALUES (?, ?, ?, ?)",
            _DEFAULT_MENU,
        )
    logger.info("Seeded default menu with %d items", len(_DEFAULT_MENU))


def get_menu(category: Optional[str] = None) -> list[dict]:
    """Return all available menu items, optionally filtered to one category."""
    with get_conn() as conn:
        if category:
            rows = conn.execute(
                "SELECT * FROM menu_items WHERE is_available = 1 AND lower(category) = ? "
                "ORDER BY name",
                (category.strip().lower(),),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT * FROM menu_items WHERE is_available = 1 ORDER BY category, name"
            ).fetchall()
    return [dict(row) for row in rows]


def get_menu_item(name: str) -> Optional[dict]:
    """
    Case-insensitive menu lookup with a forgiving fallback: an exact match
    wins; otherwise the first available item whose name contains the query
    (or vice versa) is returned, so "pepperoni pizza" still matches
    "Large Pepperoni Pizza" without the caller needing to say it verbatim.
    """
    target = name.strip().lower()
    if not target:
        return None
    with get_conn() as conn:
        exact = conn.execute(
            "SELECT * FROM menu_items WHERE lower(name) = ? AND is_available = 1", (target,)
        ).fetchone()
        if exact:
            return dict(exact)
        rows = conn.execute("SELECT * FROM menu_items WHERE is_available = 1").fetchall()
    for row in rows:
        row_name = row["name"].lower()
        if target in row_name or row_name in target:
            return dict(row)
    return None


def search_menu(query: str, limit: int = 5) -> list[dict]:
    """Fuzzy word-overlap search, used to suggest alternatives for an unrecognized item."""
    tokens = [t for t in query.strip().lower().split() if t]
    if not tokens:
        return []
    with get_conn() as conn:
        rows = conn.execute("SELECT * FROM menu_items WHERE is_available = 1").fetchall()
    scored = []
    for row in rows:
        row_name = row["name"].lower()
        score = sum(1 for t in tokens if t in row_name)
        if score > 0:
            scored.append((score, dict(row)))
    scored.sort(key=lambda pair: -pair[0])
    return [item for _, item in scored[:limit]]


# ---------------------------------------------------------------------------
# Local geofencing — no external paid APIs, pure Shapely math
# ---------------------------------------------------------------------------
# >>> REPLACE THIS with your restaurant's real delivery-zone polygon. <<<
# Coordinates are (longitude, latitude) pairs, matching Shapely's (x, y)
# convention. The example below traces a ~5km-ish box around a placeholder
# restaurant location (central Austin, TX coordinates, used only as a
# realistic example -- not a real business).
RESTAURANT_ORIGIN_LON_LAT = (-97.7431, 30.2672)

DELIVERY_ZONE_POLYGON = Polygon(
    [
        (-97.7831, 30.2972),  # NW corner
        (-97.7031, 30.2972),  # NE corner
        (-97.7031, 30.2372),  # SE corner
        (-97.7831, 30.2372),  # SW corner
        (-97.7831, 30.2972),  # close the ring
    ]
)


def is_within_delivery_zone(latitude: float, longitude: float) -> bool:
    """
    Local, fully offline point-in-polygon vicinity check.
    NOTE: Shapely's Point takes (x, y) == (longitude, latitude), not (lat, lon).
    """
    point = Point(longitude, latitude)
    return DELIVERY_ZONE_POLYGON.covers(point)


def distance_from_restaurant_km(latitude: float, longitude: float) -> float:
    """Cheap equirectangular approximation -- accurate enough for a same-city radius."""
    lon0, lat0 = RESTAURANT_ORIGIN_LON_LAT
    lat_rad = math.radians((lat0 + latitude) / 2.0)
    dx = math.radians(longitude - lon0) * math.cos(lat_rad)
    dy = math.radians(latitude - lat0)
    earth_radius_km = 6371.0
    return math.sqrt(dx * dx + dy * dy) * earth_radius_km


# ---------------------------------------------------------------------------
# Free (non-paid) geocoding via OpenStreetMap Nominatim
# ---------------------------------------------------------------------------
_NOMINATIM_URL = "https://nominatim.openstreetmap.org/search"
_last_nominatim_call = 0.0
_NOMINATIM_MIN_INTERVAL_S = 1.0  # required by Nominatim's usage policy


def geocode_address(address: str) -> Optional[dict]:
    """
    Resolve a free-text address to (lat, lon) using the free OpenStreetMap
    Nominatim API -- no API key, no billing. Usage policy caps requests at
    ~1/sec and requires a descriptive User-Agent (both handled here).

    For real production call volume, self-host Nominatim (Docker image,
    still free) or swap this for a pre-indexed local dataset (e.g. `pgeocode`
    for ZIP-level lookups) to remove the network round-trip entirely.
    """
    global _last_nominatim_call
    elapsed = time.time() - _last_nominatim_call
    if elapsed < _NOMINATIM_MIN_INTERVAL_S:
        time.sleep(_NOMINATIM_MIN_INTERVAL_S - elapsed)

    try:
        resp = requests.get(
            _NOMINATIM_URL,
            params={"q": address, "format": "json", "limit": 1},
            headers={"User-Agent": "restaurant-voice-agent/1.0 (ops@example.com)"},
            timeout=5,
        )
        _last_nominatim_call = time.time()
        resp.raise_for_status()
        results = resp.json()
        if not results:
            return None
        best = results[0]
        return {
            "latitude": float(best["lat"]),
            "longitude": float(best["lon"]),
            "display_name": best.get("display_name", address),
        }
    except (requests.RequestException, KeyError, ValueError, TypeError) as exc:
        logger.warning("Geocoding failed for %r: %s", address, exc)
        return None


# ---------------------------------------------------------------------------
# Shared per-call state (AgentSession[CallState] userdata)
# ---------------------------------------------------------------------------
@dataclass
class OrderItem:
    name: str
    quantity: int = 1
    notes: str = ""
    unit_price: float = 0.0
    description: str = ""


@dataclass
class CallState:
    caller_phone: str = "unknown"
    customer_name: Optional[str] = None
    delivery_address: Optional[str] = None
    delivery_lat: Optional[float] = None
    delivery_lng: Optional[float] = None
    is_in_delivery_zone: Optional[bool] = None
    cart: list[OrderItem] = field(default_factory=list)
    off_topic_strikes: int = 0
