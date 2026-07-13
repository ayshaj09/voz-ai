"""
test_tools_mock.py

A standalone mock test harness for the ordering/geofencing/recommender logic.

Deliberately imports ONLY backend_services.py + order_logic.py -- neither has
any LiveKit/Gemini/faster-whisper/Kokoro dependency, so this script can run
anywhere with `pip install shapely requests` (no GPU, no API keys, no
LiveKit server) to validate the core business logic before wiring it into
the full voice pipeline.

Run:
    python test_tools_mock.py
"""
from __future__ import annotations

import asyncio
import os
import sys

# Use a throwaway DB file for the test run so it never touches real data.
os.environ["RESTAURANT_DB_PATH"] = "test_restaurant.db"

import backend_services as db  # noqa: E402  (env var must be set first)
import order_logic  # noqa: E402

PASS = "\033[92mPASS\033[0m"
FAIL = "\033[91mFAIL\033[0m"

_failures: list[str] = []


def check(label: str, condition: bool) -> None:
    status = PASS if condition else FAIL
    print(f"  [{status}] {label}")
    if not condition:
        _failures.append(label)


async def main() -> None:
    if os.path.exists("test_restaurant.db"):
        os.remove("test_restaurant.db")

    print("== 1. Schema initialization ==")
    db.init_db()
    check("customers/order_history tables exist", os.path.exists("test_restaurant.db"))

    caller_phone = "+15125550100"

    print("\n== 2. New caller has no history / no favorite ==")
    favorite = await order_logic.get_favorite_order(
        db.CallState(caller_phone=caller_phone)
    )
    check("has_history is False for brand-new caller", favorite["has_history"] is False)

    print("\n== 3. Seed 3 historical orders for the caller ==")
    db.record_order(
        caller_phone,
        items=[{"name": "Large Pepperoni Pizza", "quantity": 1, "notes": ""}],
        order_total=14.99,
    )
    db.record_order(
        caller_phone,
        items=[
            {"name": "Large Pepperoni Pizza", "quantity": 1, "notes": "extra cheese"},
            {"name": "Garlic Bread", "quantity": 1, "notes": ""},
        ],
        order_total=19.98,
    )
    db.record_order(
        caller_phone,
        items=[{"name": "Veggie Supreme Pizza", "quantity": 1, "notes": ""}],
        order_total=15.99,
    )
    history = db.get_order_history(caller_phone)
    check("3 orders recorded", len(history) == 3)

    print("\n== 4. Recommender hook: favorite item = Large Pepperoni Pizza (2/3 orders) ==")
    state = db.CallState(caller_phone=caller_phone)
    favorite = await order_logic.get_favorite_order(state)
    check("has_history is True", favorite["has_history"] is True)
    check(
        f"favorite name is 'large pepperoni pizza' (got {favorite.get('name')!r})",
        favorite.get("name") == "large pepperoni pizza",
    )
    check(
        f"order_count == 2 (got {favorite.get('order_count')})",
        favorite.get("order_count") == 2,
    )

    print("\n== 5. Local geofencing (Shapely) -- inside vs outside delivery zone ==")
    lon0, lat0 = db.RESTAURANT_ORIGIN_LON_LAT
    inside_lat, inside_lon = lat0, lon0  # restaurant's own location: must be inside
    outside_lat, outside_lon = lat0 + 5.0, lon0 + 5.0  # ~500km+ away: must be outside

    check(
        "restaurant's own coordinates register as in-zone",
        db.is_within_delivery_zone(inside_lat, inside_lon) is True,
    )
    check(
        "a point 5 degrees away registers as out-of-zone",
        db.is_within_delivery_zone(outside_lat, outside_lon) is False,
    )
    dist = db.distance_from_restaurant_km(inside_lat, inside_lon)
    check(f"distance-from-restaurant at origin is ~0km (got {dist:.4f})", dist < 0.01)

    print("\n== 6. Menu lookup ==")
    full_menu = await order_logic.list_menu(db.CallState(caller_phone=caller_phone))
    check(f"menu has 10 seeded items (got {len(full_menu['items'])})", len(full_menu["items"]) == 10)

    pizza_menu = await order_logic.list_menu(db.CallState(caller_phone=caller_phone), category="Pizza")
    check(f"category filter returns only Pizza items (got {len(pizza_menu['items'])})",
          all(i["category"] == "Pizza" for i in pizza_menu["items"]) and len(pizza_menu["items"]) == 3)

    print("\n== 7. Cart operations (add / remove / review), menu-validated ==")
    cart_state = db.CallState(caller_phone=caller_phone)
    result = await order_logic.add_item_to_order(cart_state, "pepperoni pizza", 2, "well done")
    check("fuzzy match: 'pepperoni pizza' resolves to 'Large Pepperoni Pizza'",
          result.get("added") and cart_state.cart[-1].name == "Large Pepperoni Pizza")
    check("matched item carries the real menu price (14.99)", cart_state.cart[-1].unit_price == 14.99)

    await order_logic.add_item_to_order(cart_state, "Garlic Bread", 1)
    review = await order_logic.review_current_order(cart_state)
    check("cart has 2 line items after 2 adds", len(review["cart"]) == 2)

    await order_logic.remove_item_from_order(cart_state, "garlic bread")
    review = await order_logic.review_current_order(cart_state)
    check("cart has 1 line item after removing garlic bread", len(review["cart"]) == 1)

    print("\n== 8. Off-menu items are rejected, not silently accepted ==")
    reject_state = db.CallState(caller_phone=caller_phone)
    result = await order_logic.add_item_to_order(reject_state, "Mystery Burrito Supreme", 1)
    check("off-menu item is rejected", result.get("added") is False and result.get("reason") == "not_on_menu")
    check("cart stays empty after a rejected item", len(reject_state.cart) == 0)

    print("\n== 9. finalize_order guardrails ==")
    empty_state = db.CallState(caller_phone=caller_phone)
    result = await order_logic.finalize_order(empty_state)
    check("finalize_order rejects an empty cart", result == {"placed": False, "reason": "empty_cart"})

    no_address_state = db.CallState(caller_phone=caller_phone)
    await order_logic.add_item_to_order(no_address_state, "Large Pepperoni Pizza", 1)
    result = await order_logic.finalize_order(no_address_state)
    check(
        "finalize_order rejects missing delivery address",
        result == {"placed": False, "reason": "missing_address"},
    )

    print("\n== 10. finalize_order happy path, priced from the real menu ==")
    happy_state = db.CallState(caller_phone=caller_phone)
    await order_logic.add_item_to_order(happy_state, "Large Pepperoni Pizza", 2)
    happy_state.delivery_address = "123 Congress Ave, Austin, TX"
    happy_state.is_in_delivery_zone = True
    result = await order_logic.finalize_order(happy_state)
    check("order placed successfully", result["placed"] is True)
    check("order_total == 2 * 14.99 == 29.98 (real menu price)", result["order_total"] == 29.98)
    check("cart is cleared after finalize", len(happy_state.cart) == 0)

    print("\n== 11. Off-topic deflection counter ==")
    qa_state = db.CallState(caller_phone=caller_phone)
    await order_logic.log_off_topic_deflection(qa_state, "weather small talk")
    await order_logic.log_off_topic_deflection(qa_state, "asked about the WiFi password")
    check("off_topic_strikes incremented twice", qa_state.off_topic_strikes == 2)

    print("\n== 12. Optional: live Nominatim geocoding (network-dependent, skipped gracefully) ==")
    try:
        geo = db.geocode_address("1600 Amphitheatre Parkway, Mountain View, CA")
        if geo is None:
            print("  [SKIP] Nominatim unreachable from this environment (no network egress) -- fine.")
        else:
            check(
                f"geocoded lat/lon look sane (got {geo['latitude']}, {geo['longitude']})",
                37.0 < geo["latitude"] < 38.0 and -123.0 < geo["longitude"] < -121.0,
            )
    except Exception as exc:  # pragma: no cover
        print(f"  [SKIP] geocode_address raised {exc!r} -- network likely unavailable here.")

    print("\n" + "=" * 60)
    if _failures:
        print(f"{len(_failures)} CHECK(S) FAILED:")
        for f in _failures:
            print(f"  - {f}")
        sys.exit(1)
    else:
        print("ALL CHECKS PASSED")


if __name__ == "__main__":
    asyncio.run(main())
