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
    item_id        INTEGER PRIMARY KEY AUTOINCREMENT,
    name           TEXT NOT NULL UNIQUE,
    category       TEXT NOT NULL,
    price          REAL NOT NULL,
    description    TEXT NOT NULL DEFAULT '',
    is_available   INTEGER NOT NULL DEFAULT 1,
    variant_group  TEXT NOT NULL DEFAULT '',  -- e.g. "Pepperoni Pizza", "Sprite" -- groups size options of the same flavor
    size           TEXT NOT NULL DEFAULT ''   -- e.g. "Small"/"Medium"/"Large", "20oz Bottle" -- blank for single-size items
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
    needs_variant_migration = False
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

        menu_cols = {
            row["name"] for row in conn.execute("PRAGMA table_info(menu_items)")
        }
        needs_variant_migration = "variant_group" not in menu_cols
        if needs_variant_migration:
            conn.execute(
                "ALTER TABLE menu_items ADD COLUMN variant_group TEXT NOT NULL DEFAULT ''"
            )
            conn.execute(
                "ALTER TABLE menu_items ADD COLUMN size TEXT NOT NULL DEFAULT ''"
            )

    if needs_variant_migration:
        # Pre-existing installs had a flat, single-size menu -- the old rows
        # have no variant_group/size data to backfill, so replace them with
        # the expanded, size/flavor-aware default menu below instead of
        # leaving orphaned blank-variant rows around forever. Only menu_items
        # is touched here; customers/order_history are left alone.
        with _write_lock, get_conn() as conn:
            conn.execute("DELETE FROM menu_items")
        logger.info("Migrated menu_items to variant-aware schema; reseeding menu.")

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
#
# Pizzas, wings, and bottled drinks are modeled as *variants*: several rows
# sharing one `variant_group` (the flavor, e.g. "Pepperoni Pizza") with a
# distinct `size` each (e.g. "Small"/"Medium"/"Large"). `name` stays the full,
# unambiguous display name ("Large Pepperoni Pizza") so exact matches and
# order-history text still work the same as a flat menu; `variant_group`/
# `size` are what let resolve_menu_item() notice "pepperoni pizza" (no size
# given) is ambiguous and ask the caller to pick one instead of guessing.
# Items with no size options (Bottled Water, Garlic Bread, ...) just leave
# `variant_group`/`size` blank.
# ---------------------------------------------------------------------------
_PIZZA_SIZES = [("Small", 0.0), ("Medium", 2.0), ("Large", 4.0)]
_PIZZA_FLAVORS = [
    ("Pepperoni Pizza", 10.99, "Mozzarella, pepperoni"),
    ("Veggie Supreme Pizza", 11.99, "Peppers, onions, mushrooms, black olives"),
    ("Margherita Pizza", 9.99, "Fresh mozzarella, basil, San Marzano tomato"),
    ("BBQ Chicken Pizza", 11.49, "Grilled chicken, red onion, BBQ sauce drizzle"),
    ("Hawaiian Pizza", 10.49, "Ham, pineapple, mozzarella"),
    ("Four Cheese Pizza", 10.99, "Mozzarella, parmesan, provolone, ricotta"),
]

_DRINK_SIZES = [("12oz Can", 0.0), ("20oz Bottle", 0.5), ("2-Liter Bottle", 2.0)]
_DRINK_FLAVORS = [
    ("Coke", 1.99, ""),
    ("Diet Coke", 1.99, ""),
    ("Sprite", 1.99, ""),
]


def _build_default_menu() -> list[tuple[str, str, float, str, str, str]]:
    """(name, category, price, description, variant_group, size)"""
    menu: list[tuple[str, str, float, str, str, str]] = []

    for flavor, base_price, description in _PIZZA_FLAVORS:
        for size, upcharge in _PIZZA_SIZES:
            menu.append(
                (
                    f"{size} {flavor}",
                    "Pizza",
                    round(base_price + upcharge, 2),
                    description,
                    flavor,
                    size,
                )
            )

    for flavor, base_price, description in _DRINK_FLAVORS:
        for size, upcharge in _DRINK_SIZES:
            menu.append(
                (
                    f"{flavor} - {size}",
                    "Drinks",
                    round(base_price + upcharge, 2),
                    description,
                    flavor,
                    size,
                )
            )
    menu.append(("Bottled Water", "Drinks", 1.99, "", "", ""))

    menu.append(("Garlic Bread", "Sides", 5.99, "Toasted with garlic butter and herbs", "", ""))
    menu.append(("Caesar Salad", "Sides", 7.49, "Romaine, parmesan, croutons, Caesar dressing", "", ""))
    for size, price in (("8-Piece", 9.99), ("16-Piece", 17.99)):
        menu.append(
            (
                f"Buffalo Wings ({size})",
                "Sides",
                price,
                "Choice of mild, hot, or BBQ sauce",
                "Buffalo Wings",
                size,
            )
        )

    menu.append(("Chocolate Chip Cookie", "Desserts", 3.49, "Baked in-house", "", ""))
    menu.append(("Brownie", "Desserts", 4.49, "Fudgy, topped with chocolate chips", "", ""))

    return menu


_DEFAULT_MENU = _build_default_menu()


def seed_default_menu() -> None:
    """Populate menu_items with sample data the first time the DB is created.
    No-op if the table already has rows (so it's safe to call on every startup)."""
    with _write_lock, get_conn() as conn:
        existing = conn.execute("SELECT COUNT(*) AS c FROM menu_items").fetchone()["c"]
        if existing > 0:
            return
        conn.executemany(
            """INSERT INTO menu_items
               (name, category, price, description, variant_group, size)
               VALUES (?, ?, ?, ?, ?, ?)""",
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
    """
    Lightweight local retrieval over the menu: scores every available item by
    token overlap against name/variant_group (weighted highest), then
    category/description, and returns the top matches -- one row per flavor
    (variant_group) so a vague query like "pizza" doesn't return the same
    flavor 3 times over (once per size).

    This is the full retrieval step of the menu's RAG pipeline: as the menu
    grows (more flavors/sizes), the system prompt only ever carries a
    condensed summary (see main.py's _format_menu_for_prompt) -- the agent
    calls this (via the `search_menu` tool) or `list_menu` to pull back just
    the specific items relevant to what the caller asked, instead of the
    whole catalog being reprocessed by the LLM on every turn. Deliberately a
    local lexical scorer rather than an embedding model: embeddings would add
    a network/model round trip to every menu question, which is the exact
    latency this whole pipeline exists to avoid.
    """
    tokens = [t for t in query.strip().lower().split() if t]
    if not tokens:
        return []
    with get_conn() as conn:
        rows = conn.execute("SELECT * FROM menu_items WHERE is_available = 1").fetchall()
    scored = []
    for row in rows:
        weighted_fields = (
            (row["name"].lower(), 3),
            ((row["variant_group"] or "").lower(), 3),
            (row["category"].lower(), 1),
            (row["description"].lower(), 1),
        )
        score = sum(weight for text, weight in weighted_fields for t in tokens if t in text)
        if score > 0:
            scored.append((score, dict(row)))
    scored.sort(key=lambda pair: -pair[0])

    deduped: list[dict] = []
    seen_groups: set[str] = set()
    for _score, item in scored:
        key = item["variant_group"] or item["name"]
        if key in seen_groups:
            continue
        seen_groups.add(key)
        deduped.append(item)
        if len(deduped) >= limit:
            break
    return deduped


def _summarize_variant_groups(rows: list[dict]) -> list[dict]:
    """Collapse a list of menu rows into one summary entry per flavor/variant
    group (category, available sizes, price range) -- used when a query is
    too vague to pick a single flavor (e.g. bare "pizza")."""
    groups: dict[str, list[dict]] = {}
    order: list[str] = []
    for row in rows:
        key = row["variant_group"] or row["name"]
        if key not in groups:
            groups[key] = []
            order.append(key)
        groups[key].append(row)
    summary = []
    for key in order:
        items = groups[key]
        prices = [i["price"] for i in items]
        summary.append(
            {
                "variant_group": key,
                "category": items[0]["category"],
                "sizes": sorted({i["size"] for i in items if i["size"]}),
                "price_range": [min(prices), max(prices)],
            }
        )
    return summary


def resolve_menu_item(query: str, size: str = "") -> dict:
    """
    Resolve a caller's spoken item request to exactly one menu row -- or, if
    the request is ambiguous, report *why* instead of guessing:

      {"status": "found", "item": {...}}
      {"status": "ambiguous", "reason": "needs_size", "variant_group": "Pepperoni Pizza",
       "options": [<row>, ...]}                          -- e.g. "pepperoni pizza" alone
      {"status": "ambiguous", "reason": "needs_flavor",
       "options": [<variant-group summary>, ...]}         -- e.g. bare "pizza"
      {"status": "not_found", "suggestions": [<row>, ...]}

    This is what makes multi-size/multi-flavor items ("which size Sprite?",
    "which pizza?") a real disambiguation step instead of silently defaulting
    to the first row that matches -- the caller decides, not a guess.
    """
    target = query.strip().lower()
    if not target:
        return {"status": "not_found", "suggestions": []}

    with get_conn() as conn:
        rows = [dict(r) for r in conn.execute(
            "SELECT * FROM menu_items WHERE is_available = 1"
        ).fetchall()]

    # 1. Exact full-name match covers the caller (or agent) already saying
    #    both flavor and size, e.g. "large pepperoni pizza", "sprite - 20oz
    #    bottle", or a single-size item like "bottled water".
    for row in rows:
        if row["name"].lower() == target:
            return {"status": "found", "item": row}

    size_hint = size.strip().lower()

    def _narrow_by_size(candidates: list[dict]) -> list[dict]:
        """Filter candidates down using an explicit `size` arg, or -- failing
        that -- any size-describing word the caller already said inside
        item_name itself (e.g. "sprite bottle" narrows out the can and the
        2-liter down to just the bottle... and further down to exactly one
        if only one remaining size shares that word). Returns whatever
        subset matched (which may still be >1, i.e. still ambiguous but with
        fewer, more relevant options) -- empty if nothing matched at all."""
        if size_hint:
            return [c for c in candidates if size_hint in c["size"].lower()]
        target_words = set(target.replace("-", " ").split())
        return [
            c for c in candidates
            if c["size"] and set(c["size"].lower().replace("-", " ").split()) & target_words
        ]

    # 2. Match by variant_group (flavor). An exact word-set match (e.g.
    #    "coke" == {"coke"}) takes priority over loose substring matching --
    #    without this, a plain substring check would make "coke" match BOTH
    #    "Coke" and "Diet Coke" (since "coke" is a substring of "diet coke"),
    #    forcing an unwanted flavor question every time someone orders a
    #    plain Coke. Only fall back to forgiving substring matching (for
    #    partial flavor names, e.g. "pepperoni" -> "Pepperoni Pizza") when no
    #    variant_group's words match the query exactly.
    target_words = set(target.split())
    distinct_variant_groups = {row["variant_group"] for row in rows if row["variant_group"]}
    exact_group = next(
        (g for g in distinct_variant_groups if set(g.lower().split()) == target_words),
        None,
    )
    if exact_group is not None:
        group_matches = [row for row in rows if row["variant_group"] == exact_group]
    else:
        group_matches = [
            row for row in rows
            if row["variant_group"]
            and (row["variant_group"].lower() in target or target in row["variant_group"].lower())
        ]
    if group_matches:
        distinct_groups = {r["variant_group"] for r in group_matches}
        if len(distinct_groups) == 1:
            if len(group_matches) == 1:
                return {"status": "found", "item": group_matches[0]}
            narrowed = _narrow_by_size(group_matches)
            if len(narrowed) == 1:
                return {"status": "found", "item": narrowed[0]}
            return {
                "status": "ambiguous",
                "reason": "needs_size",
                "variant_group": group_matches[0]["variant_group"],
                "options": narrowed or group_matches,
            }
        # Matched several different flavors (e.g. bare "pizza") -- too vague,
        # ask which flavor instead of picking one.
        return {
            "status": "ambiguous",
            "reason": "needs_flavor",
            "options": _summarize_variant_groups(group_matches),
        }

    # 3. Fallback: forgiving substring match against the plain item name --
    #    covers single-size items (Garlic Bread, Bottled Water) and anything
    #    whose variant_group didn't happen to match above.
    name_matches = [
        row for row in rows
        if target in row["name"].lower() or row["name"].lower() in target
    ]
    if len(name_matches) == 1:
        return {"status": "found", "item": name_matches[0]}
    if len(name_matches) > 1:
        distinct_groups = {m["variant_group"] or m["name"] for m in name_matches}
        if len(distinct_groups) == 1:
            narrowed = _narrow_by_size(name_matches)
            if len(narrowed) == 1:
                return {"status": "found", "item": narrowed[0]}
            return {
                "status": "ambiguous",
                "reason": "needs_size",
                "variant_group": next(iter(distinct_groups)),
                "options": narrowed or name_matches,
            }
        return {
            "status": "ambiguous",
            "reason": "needs_flavor",
            "options": _summarize_variant_groups(name_matches),
        }

    # 4. Nothing matched at all -- suggest close alternatives.
    return {"status": "not_found", "suggestions": search_menu(query)}


def group_menu_for_voice(items: list[dict]) -> list[dict]:
    """
    Reshape a flat list of menu rows (as returned by get_menu) into one entry
    per flavor/item with its size options nested underneath, e.g.:

        {"name": "Pepperoni Pizza", "category": "Pizza", "description": "...",
         "options": [{"size": "Small", "full_name": "Small Pepperoni Pizza", "price": 10.99}, ...]}

    Used for tool responses the agent reads back to the caller (list_menu) so
    a "what pizzas do you have" question surfaces flavors with their size/
    price choices instead of 18 near-duplicate size rows.
    """
    groups: dict[tuple[str, str], dict] = {}
    order: list[tuple[str, str]] = []
    for item in items:
        key = (item["category"], item["variant_group"] or item["name"])
        if key not in groups:
            groups[key] = {
                "name": item["variant_group"] or item["name"],
                "category": item["category"],
                "description": item["description"],
                "options": [],
            }
            order.append(key)
        groups[key]["options"].append(
            {"size": item["size"], "full_name": item["name"], "price": item["price"]}
        )
    return [groups[key] for key in order]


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
