"""
test_tools_mock.py

A standalone mock test harness for the ordering/geofencing/recommender logic.

Deliberately imports ONLY backend_services.py, menu_logic.py, and
order_logic.py -- none has any LiveKit/OpenAI/faster-whisper/Kokoro
dependency, so this script can run anywhere with `pip install shapely
requests httpx` (no GPU, no API keys, no LiveKit server, and -- since this
rewrite -- no running Node/MongoDB backend either) to validate the core
business logic before wiring it into the full voice pipeline.

Menu/customer/order data now lives in the vozai app Node/Express + MongoDB
backend (voz_api_client.py), reached over HTTP. Rather than standing up a
real Node server + Mongo as a test fixture, this harness monkeypatches
voz_api_client's functions with an in-memory `_FakeBackend` that reproduces
the exact same behavior the old local SQLite backend_services.py used to
provide (including the old 34-item default menu catalog, kept here as
fixture data since production menu seeding moved to vozai app/backend/seed.js)
-- keeping this test fast and independent of any running service.

Run:
    python test_tools_mock.py
"""
from __future__ import annotations

import asyncio
import sys
from collections import Counter
from typing import Optional

import backend_services as db
import menu_logic
import order_logic
import voz_api_client as api

PASS = "\033[92mPASS\033[0m"
FAIL = "\033[91mFAIL\033[0m"

_failures: list[str] = []

TEST_RESTAURANT_ID = "test-restaurant"


def check(label: str, condition: bool) -> None:
    status = PASS if condition else FAIL
    print(f"  [{status}] {label}")
    if not condition:
        _failures.append(label)


# ---------------------------------------------------------------------------
# Fixture menu -- the same size/flavor catalog backend_services.py used to
# seed into SQLite by default, kept here purely as test data now that real
# menu seeding lives in vozai app/backend/seed.js.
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
_DRINK_FLAVORS = [("Coke", 1.99, ""), ("Diet Coke", 1.99, ""), ("Sprite", 1.99, "")]


def _build_test_menu() -> list[dict]:
    menu: list[dict] = []
    for flavor, base_price, description in _PIZZA_FLAVORS:
        for size, upcharge in _PIZZA_SIZES:
            menu.append(
                {
                    "name": f"{size} {flavor}",
                    "category": "Pizza",
                    "price": round(base_price + upcharge, 2),
                    "description": description,
                    "variant_group": flavor,
                    "size": size,
                }
            )
    for flavor, base_price, description in _DRINK_FLAVORS:
        for size, upcharge in _DRINK_SIZES:
            menu.append(
                {
                    "name": f"{flavor} - {size}",
                    "category": "Drinks",
                    "price": round(base_price + upcharge, 2),
                    "description": description,
                    "variant_group": flavor,
                    "size": size,
                }
            )
    menu.append({"name": "Bottled Water", "category": "Drinks", "price": 1.99, "description": "", "variant_group": "", "size": ""})
    menu.append({"name": "Garlic Bread", "category": "Sides", "price": 5.99, "description": "Toasted with garlic butter and herbs", "variant_group": "", "size": ""})
    menu.append({"name": "Caesar Salad", "category": "Sides", "price": 7.49, "description": "Romaine, parmesan, croutons, Caesar dressing", "variant_group": "", "size": ""})
    for size, price in (("8-Piece", 9.99), ("16-Piece", 17.99)):
        menu.append({"name": f"Buffalo Wings ({size})", "category": "Sides", "price": price, "description": "Choice of mild, hot, or BBQ sauce", "variant_group": "Buffalo Wings", "size": size})
    menu.append({"name": "Chocolate Chip Cookie", "category": "Desserts", "price": 3.49, "description": "Baked in-house", "variant_group": "", "size": ""})
    menu.append({"name": "Brownie", "category": "Desserts", "price": 4.49, "description": "Fudgy, topped with chocolate chips", "variant_group": "", "size": ""})
    return menu


# ---------------------------------------------------------------------------
# In-memory fake standing in for the vozai app Node/Express + MongoDB API,
# monkeypatched onto voz_api_client's module-level functions below. Mirrors
# the exact behavior the old local SQLite backend_services.py provided.
# ---------------------------------------------------------------------------
class _FakeBackend:
    def __init__(self) -> None:
        self.menu = _build_test_menu()
        self.customers: dict[str, dict] = {}
        self.orders: list[dict] = []
        self._next_id = 1

    async def get_menu(self, restaurant_id: str) -> list[dict]:
        return [dict(row) for row in self.menu]

    async def get_customer_profile(self, restaurant_id: str, phone_number: str) -> Optional[dict]:
        existing = self.customers.get(phone_number)
        return dict(existing) if existing else None

    async def upsert_customer(
        self,
        restaurant_id: str,
        phone_number: str,
        name: Optional[str] = None,
        address: Optional[str] = None,
        address_lat: Optional[float] = None,
        address_lng: Optional[float] = None,
    ) -> dict:
        existing = self.customers.setdefault(
            phone_number,
            {"phone_number": phone_number, "name": None, "address": None, "address_lat": None, "address_lng": None},
        )
        if name is not None:
            existing["name"] = name
        if address is not None:
            existing["address"] = address
        if address_lat is not None:
            existing["address_lat"] = address_lat
        if address_lng is not None:
            existing["address_lng"] = address_lng
        return dict(existing)

    def _orders_for(self, phone_number: str) -> list[dict]:
        return [o for o in self.orders if o["phone_number"] == phone_number]

    async def get_last_order(self, restaurant_id: str, phone_number: str) -> Optional[dict]:
        matches = self._orders_for(phone_number)
        return dict(matches[-1]) if matches else None

    async def get_order_status(self, restaurant_id: str, phone_number: str) -> Optional[dict]:
        return await self.get_last_order(restaurant_id, phone_number)

    async def get_favorite_item(self, restaurant_id: str, phone_number: str) -> Optional[dict]:
        history = self._orders_for(phone_number)
        if not history:
            return None
        order_counter: Counter = Counter()
        quantity_counter: Counter = Counter()
        for order in history:
            seen_in_this_order = set()
            for item in order["items"]:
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
        return {"name": top_item, "order_count": order_count, "total_quantity": quantity_counter[top_item]}

    async def post_order(self, restaurant_id: str, phone_number: str, items: list[dict], order_total: float) -> dict:
        order_id = str(self._next_id)
        call_log_id = f"calllog-{self._next_id}"
        self._next_id += 1
        self.orders.append(
            {
                "order_id": order_id,
                "phone_number": phone_number,
                "items": [{"name": i["name"], "quantity": i["quantity"], "notes": i.get("notes", "")} for i in items],
                "order_total": order_total,
                "status": "new",  # matches Mongo's Order.status default, not old SQLite's "received"
                "created_at": "2026-01-01T00:00:00Z",
            }
        )
        return {"order_id": order_id, "call_log_id": call_log_id}

    async def update_call_log(self, restaurant_id, call_log_id, duration_seconds, transcript) -> None:
        pass  # not exercised by these tests -- see call_visualizer.py

    async def post_call_end_no_order(self, restaurant_id, phone_number, duration_seconds, transcript) -> None:
        pass  # not exercised by these tests -- see call_visualizer.py


def _install_fake_backend() -> _FakeBackend:
    fake = _FakeBackend()
    api.get_menu = fake.get_menu
    api.get_customer_profile = fake.get_customer_profile
    api.upsert_customer = fake.upsert_customer
    api.get_last_order = fake.get_last_order
    api.get_order_status = fake.get_order_status
    api.get_favorite_item = fake.get_favorite_item
    api.post_order = fake.post_order
    api.update_call_log = fake.update_call_log
    api.post_call_end_no_order = fake.post_call_end_no_order
    return fake


def _new_state(**overrides) -> db.CallState:
    return db.CallState(restaurant_id=TEST_RESTAURANT_ID, **overrides)


async def main() -> None:
    fake = _install_fake_backend()
    caller_phone = "+15125550100"

    print("== 1. New caller has no history / no favorite ==")
    favorite = await order_logic.get_favorite_order(_new_state(caller_phone=caller_phone))
    check("has_history is False for brand-new caller", favorite["has_history"] is False)

    print("\n== 2. Seed 3 historical orders for the caller ==")
    await fake.post_order(
        TEST_RESTAURANT_ID, caller_phone,
        items=[{"name": "Large Pepperoni Pizza", "quantity": 1, "notes": ""}],
        order_total=14.99,
    )
    await fake.post_order(
        TEST_RESTAURANT_ID, caller_phone,
        items=[
            {"name": "Large Pepperoni Pizza", "quantity": 1, "notes": "extra cheese"},
            {"name": "Garlic Bread", "quantity": 1, "notes": ""},
        ],
        order_total=19.98,
    )
    await fake.post_order(
        TEST_RESTAURANT_ID, caller_phone,
        items=[{"name": "Veggie Supreme Pizza", "quantity": 1, "notes": ""}],
        order_total=15.99,
    )
    check("3 orders recorded", len(fake._orders_for(caller_phone)) == 3)

    print("\n== 3. Recommender hook: favorite item = Large Pepperoni Pizza (2/3 orders) ==")
    state = _new_state(caller_phone=caller_phone)
    favorite = await order_logic.get_favorite_order(state)
    check("has_history is True", favorite["has_history"] is True)
    check(
        f"favorite name is 'large pepperoni pizza' (got {favorite.get('name')!r})",
        favorite.get("name") == "large pepperoni pizza",
    )
    check(f"order_count == 2 (got {favorite.get('order_count')})", favorite.get("order_count") == 2)

    print("\n== 4. Local geofencing (Shapely) -- inside vs outside delivery zone (unchanged, dormant helpers) ==")
    lon0, lat0 = db.RESTAURANT_ORIGIN_LON_LAT
    inside_lat, inside_lon = lat0, lon0
    outside_lat, outside_lon = lat0 + 5.0, lon0 + 5.0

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

    print("\n== 5. Menu lookup ==")
    full_menu = await order_logic.list_menu(_new_state(caller_phone=caller_phone))
    flat_menu = await api.get_menu(TEST_RESTAURANT_ID)
    check(f"menu has 34 fixture rows (got {len(flat_menu)})", len(flat_menu) == 34)
    check(
        f"list_menu groups rows by flavor (got {len(full_menu['items'])} groups)",
        len(full_menu["items"]) < len(flat_menu),
    )

    pizza_menu = await order_logic.list_menu(_new_state(caller_phone=caller_phone), category="Pizza")
    check(
        f"category filter returns only Pizza flavors, 3 sizes each (got {len(pizza_menu['items'])} flavors)",
        all(g["category"] == "Pizza" for g in pizza_menu["items"])
        and len(pizza_menu["items"]) == 6
        and all(len(g["options"]) == 3 for g in pizza_menu["items"]),
    )

    print("\n== 6. Multi-size/multi-flavor disambiguation (menu_logic.resolve_menu_item) ==")
    rows = fake.menu
    ambiguous_flavor = menu_logic.resolve_menu_item(rows, "pizza")
    check(
        "bare 'pizza' is ambiguous -- asks which flavor",
        ambiguous_flavor["status"] == "ambiguous" and ambiguous_flavor["reason"] == "needs_flavor",
    )

    ambiguous_size = menu_logic.resolve_menu_item(rows, "pepperoni pizza")
    check(
        "'pepperoni pizza' (no size) is ambiguous -- asks which size",
        ambiguous_size["status"] == "ambiguous"
        and ambiguous_size["reason"] == "needs_size"
        and len(ambiguous_size["options"]) == 3,
    )

    resolved_by_size_arg = menu_logic.resolve_menu_item(rows, "pepperoni pizza", size="Small")
    check(
        "'pepperoni pizza' + size='Small' resolves directly",
        resolved_by_size_arg["status"] == "found"
        and resolved_by_size_arg["item"]["name"] == "Small Pepperoni Pizza",
    )

    resolved_by_full_name = menu_logic.resolve_menu_item(rows, "large pepperoni pizza")
    check(
        "'large pepperoni pizza' (size in the name) resolves directly",
        resolved_by_full_name["status"] == "found"
        and resolved_by_full_name["item"]["price"] == 14.99,
    )

    sprite_ambiguous = menu_logic.resolve_menu_item(rows, "sprite")
    check(
        "bare 'sprite' is ambiguous across its 3 bottle sizes",
        sprite_ambiguous["status"] == "ambiguous" and len(sprite_ambiguous["options"]) == 3,
    )
    sprite_narrowed = menu_logic.resolve_menu_item(rows, "sprite bottle")
    check(
        "'sprite bottle' narrows out the can, still ambiguous between bottle/2-liter",
        sprite_narrowed["status"] == "ambiguous" and len(sprite_narrowed["options"]) == 2,
    )

    single_size_item = menu_logic.resolve_menu_item(rows, "garlic bread")
    check(
        "single-size item ('garlic bread') resolves directly, no size question",
        single_size_item["status"] == "found",
    )

    print("\n== 7. Cart operations (add / remove / review), menu-validated ==")
    cart_state = _new_state(caller_phone=caller_phone)
    ambiguous_add = await order_logic.add_item_to_order(cart_state, "pepperoni pizza", 2, "well done")
    check(
        "adding a bare flavor with size variants is rejected pending disambiguation",
        ambiguous_add.get("added") is False and ambiguous_add.get("reason") == "needs_size",
    )
    check("cart stays empty until the caller picks a size", len(cart_state.cart) == 0)

    result = await order_logic.add_item_to_order(cart_state, "pepperoni pizza", 2, "well done", size="Large")
    check(
        "add with size='Large' resolves to 'Large Pepperoni Pizza'",
        result.get("added") and cart_state.cart[-1].name == "Large Pepperoni Pizza",
    )
    check("matched item carries the real menu price (14.99)", cart_state.cart[-1].unit_price == 14.99)

    await order_logic.add_item_to_order(cart_state, "Garlic Bread", 1)
    review = await order_logic.review_current_order(cart_state)
    check("cart has 2 line items after 2 adds", len(review["cart"]) == 2)

    await order_logic.remove_item_from_order(cart_state, "garlic bread")
    review = await order_logic.review_current_order(cart_state)
    check("cart has 1 line item after removing garlic bread", len(review["cart"]) == 1)

    print("\n== 8. Off-menu items are rejected, not silently accepted ==")
    reject_state = _new_state(caller_phone=caller_phone)
    result = await order_logic.add_item_to_order(reject_state, "Mystery Burrito Supreme", 1)
    check("off-menu item is rejected", result.get("added") is False and result.get("reason") == "not_on_menu")
    check("cart stays empty after a rejected item", len(reject_state.cart) == 0)

    print("\n== 9. save_customer_profile rejects placeholder names / incomplete addresses ==")
    profile_state = _new_state(caller_phone=caller_phone)
    bad_name = await order_logic.save_customer_profile(profile_state, "customer", "123 Congress Ave, Austin")
    check(
        "placeholder name ('customer') is rejected",
        bad_name.get("saved") is False and bad_name.get("reason") == "invalid_name",
    )
    check("customer_name stays unset after a rejected name", profile_state.customer_name is None)

    bad_address = await order_logic.save_customer_profile(profile_state, "Jordan Smith", "Congress Ave")
    check(
        "incomplete address (no house number/city) is rejected",
        bad_address.get("saved") is False and bad_address.get("reason") == "incomplete_address",
    )
    check("delivery_address stays unset after a rejected address", profile_state.delivery_address is None)

    good_profile = await order_logic.save_customer_profile(
        profile_state, "Jordan Smith", "123 Congress Ave, Downtown Austin"
    )
    check("a real name + full address (number/street/city) is saved", good_profile.get("saved") is True)
    check("customer_name is now set", profile_state.customer_name == "Jordan Smith")

    print("\n== 10. finalize_order guardrails ==")
    unconfirmed_state = _new_state(caller_phone=caller_phone)
    await order_logic.add_item_to_order(unconfirmed_state, "Large Pepperoni Pizza", 1)
    unconfirmed_state.customer_name = "Jordan Smith"
    unconfirmed_state.delivery_address = "123 Congress Ave, Downtown Austin"
    unconfirmed_state.is_in_delivery_zone = True
    result = await order_logic.finalize_order(unconfirmed_state)  # confirmed defaults to False
    check("finalize_order rejects an unconfirmed order", result.get("reason") == "not_confirmed")
    check("cart is untouched when not confirmed", len(unconfirmed_state.cart) == 1)

    empty_state = _new_state(caller_phone=caller_phone)
    result = await order_logic.finalize_order(empty_state, confirmed=True)
    check("finalize_order rejects an empty cart", result == {"placed": False, "reason": "empty_cart"})

    no_name_state = _new_state(caller_phone=caller_phone)
    await order_logic.add_item_to_order(no_name_state, "Large Pepperoni Pizza", 1)
    no_name_state.delivery_address = "123 Congress Ave, Downtown Austin"
    result = await order_logic.finalize_order(no_name_state, confirmed=True)
    check("finalize_order rejects a missing customer name", result == {"placed": False, "reason": "missing_name"})

    no_address_state = _new_state(caller_phone=caller_phone)
    await order_logic.add_item_to_order(no_address_state, "Large Pepperoni Pizza", 1)
    no_address_state.customer_name = "Jordan Smith"
    result = await order_logic.finalize_order(no_address_state, confirmed=True)
    check("finalize_order rejects missing delivery address", result == {"placed": False, "reason": "missing_address"})

    print("\n== 11. finalize_order happy path, priced from the real menu ==")
    happy_state = _new_state(caller_phone=caller_phone)
    await order_logic.add_item_to_order(happy_state, "Large Pepperoni Pizza", 2)
    happy_state.customer_name = "Jordan Smith"
    happy_state.delivery_address = "123 Congress Ave, Downtown Austin"
    happy_state.is_in_delivery_zone = True
    review = await order_logic.review_current_order(happy_state)
    check("review_current_order reports subtotal == 29.98", review["subtotal"] == 29.98)
    result = await order_logic.finalize_order(happy_state, confirmed=True)
    check("order placed successfully", result["placed"] is True)
    check("order_total == 2 * 14.99 == 29.98 (real menu price)", result["order_total"] == 29.98)
    check("cart is cleared after finalize", len(happy_state.cart) == 0)
    check("order_finalized flag set (tells call_visualizer not to double-post)", happy_state.order_finalized is True)
    placed_order_id = result["order_id"]

    print("\n== 12. Upsell suggestions exclude items already in the cart ==")
    upsell_state = _new_state(caller_phone=caller_phone)
    await order_logic.add_item_to_order(upsell_state, "Large Pepperoni Pizza", 1)
    upsell = await order_logic.get_upsell_suggestions(upsell_state)
    check(
        "pizza-only cart gets Drinks + Desserts suggestions",
        any(i["category"] == "Drinks" for i in upsell["suggestions"])
        and any(i["category"] == "Desserts" for i in upsell["suggestions"]),
    )
    await order_logic.add_item_to_order(upsell_state, "Coke", 1, size="12oz Can")
    await order_logic.add_item_to_order(upsell_state, "Chocolate Chip Cookie", 1)
    upsell_after = await order_logic.get_upsell_suggestions(upsell_state)
    check("no suggestions once cart already has a drink + dessert", upsell_after["suggestions"] == [])

    print("\n== 13. Order status lookup ==")
    status_check = await order_logic.check_order_status(_new_state(caller_phone=caller_phone))
    check("check_order_status finds the just-placed order", status_check.get("found") is True)
    check(
        f"just-placed order starts as 'new' (Mongo's Order.status default, got {status_check.get('status')!r})",
        status_check.get("status") == "new",
    )
    check("check_order_status returns the real order id", status_check.get("order_id") == placed_order_id)

    print("\n== 14. Off-topic deflection counter ==")
    qa_state = _new_state(caller_phone=caller_phone)
    await order_logic.log_off_topic_deflection(qa_state, "weather small talk")
    await order_logic.log_off_topic_deflection(qa_state, "asked about the WiFi password")
    check("off_topic_strikes incremented twice", qa_state.off_topic_strikes == 2)

    print("\n== 15. Optional: live Nominatim geocoding (network-dependent, skipped gracefully) ==")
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
