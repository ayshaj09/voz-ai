"""
order_logic.py

Pure, framework-agnostic business logic for the restaurant ordering flow.
Every function here takes a `CallState` directly and returns a plain dict --
there is NO import of livekit-agents anywhere in this file. This is what
makes it possible to unit test the entire ordering/geofencing flow (see
test_tools_mock.py) without installing the voice stack (LiveKit, Gemini,
faster-whisper, Kokoro) at all.

agent_tools.py wraps each of these in a thin `@function_tool` so Gemini 3
Flash can call them; that's the ONLY place LiveKit-specific glue lives.
"""
from __future__ import annotations

import asyncio
import logging

import backend_services as db
from backend_services import CallState, OrderItem

logger = logging.getLogger("order_logic")


async def get_favorite_order(state: CallState) -> dict:
    """Look up the caller's single most-frequently-ordered item."""
    favorite = await asyncio.to_thread(db.get_favorite_item, state.caller_phone)
    if not favorite:
        return {"has_history": False}
    return {"has_history": True, **favorite}


async def add_item_to_order(
    state: CallState,
    item_name: str,
    quantity: int = 1,
    special_instructions: str = "",
) -> dict:
    """
    Add a menu item (with quantity/notes) to the in-progress cart. Validates
    the name against the real `menu_items` table -- rejects items that
    aren't on the menu instead of silently accepting anything the caller
    (or the LLM) says, and attaches the real price so `finalize_order`
    totals correctly instead of guessing.
    """
    menu_item = await asyncio.to_thread(db.get_menu_item, item_name)
    if menu_item is None:
        suggestions = await asyncio.to_thread(db.search_menu, item_name)
        return {
            "added": False,
            "reason": "not_on_menu",
            "message": f"'{item_name}' isn't on the menu.",
            "suggestions": [item["name"] for item in suggestions],
        }

    state.cart.append(
        OrderItem(
            name=menu_item["name"],
            quantity=max(1, int(quantity)),
            notes=special_instructions.strip(),
            unit_price=menu_item["price"],
            description=menu_item.get("description", ""),
        )
    )
    # Deliberately NOT returning a running total here -- only
    # `review_current_order` computes/returns a subtotal. This keeps the LLM
    # from improvising a price after each add (that's what was causing
    # inconsistent totals during read-back).
    return {"added": True, "cart": [item.__dict__ for item in state.cart]}


async def list_menu(state: CallState, category: str = "") -> dict:
    """Return the current available menu, optionally filtered to one category."""
    items = await asyncio.to_thread(db.get_menu, category or None)
    return {"items": items}


async def remove_item_from_order(state: CallState, item_name: str) -> dict:
    """
    Remove a previously added item from the cart. Uses the same forgiving
    substring match as `add_item_to_order`/menu lookup (e.g. "pizza" matches
    a cart line named "Large Pepperoni Pizza") instead of requiring an exact
    name -- an exact-only match was silently failing on vague references,
    forcing an extra back-and-forth turn to get the item removed (this is
    what shows up as "removing an item takes longer than other replies").
    """
    before = len(state.cart)
    target = item_name.strip().lower()
    if target:
        state.cart[:] = [
            item
            for item in state.cart
            if target not in item.name.lower() and item.name.lower() not in target
        ]
    removed = before != len(state.cart)
    return {"removed": removed, "cart": [item.__dict__ for item in state.cart]}


async def review_current_order(state: CallState) -> dict:
    """Return the current cart contents plus the subtotal, e.g. to read back
    for confirmation -- read the returned `subtotal` out loud rather than
    adding up prices yourself."""
    cart = [item.__dict__ for item in state.cart]
    subtotal = round(sum(item["quantity"] * item["unit_price"] for item in cart), 2)
    return {"cart": cart, "subtotal": subtotal}


async def get_upsell_suggestions(state: CallState) -> dict:
    """
    Suggest a drink and/or dessert the caller hasn't already ordered, for a
    single low-pressure upsell offer before the order is read back. Returns
    an empty list if the cart already has something from both categories.
    """
    menu_items = await asyncio.gather(
        *(asyncio.to_thread(db.get_menu_item, item.name) for item in state.cart)
    )
    cart_categories = {mi["category"] for mi in menu_items if mi}
    wanted_categories = [c for c in ("Drinks", "Desserts") if c not in cart_categories]
    if not wanted_categories:
        return {"suggestions": []}

    category_results = await asyncio.gather(
        *(asyncio.to_thread(db.get_menu, category) for category in wanted_categories)
    )
    suggestions = [item for items in category_results for item in items]
    return {"suggestions": suggestions}


async def check_delivery_zone(state: CallState, address: str) -> dict:
    """
    Quick "do you deliver to me?" check, without persisting anything to the
    customer's profile yet.

    NOTE: geofencing/vicinity checking is DISABLED for now -- both the
    Shapely polygon check AND the Nominatim geocode network call are
    commented out below. DELIVERY_ZONE_POLYGON in backend_services.py is
    just a placeholder box around Austin, TX, so every real address was
    resolving as "outside the zone", and the live network round-trip to
    Nominatim was adding latency/failure risk mid-call. Delivery is treated
    as available everywhere for every address until a real polygon (or a
    proper delivery-radius API) is wired up. To re-enable, uncomment the
    geocode + is_within_delivery_zone block below.
    """
    # geo = db.geocode_address(address)
    # if geo is None:
    #     return {"resolved": False, "message": "Could not resolve that address."}
    # in_zone = db.is_within_delivery_zone(geo["latitude"], geo["longitude"])
    return {
        "resolved": True,
        "in_delivery_zone": True,
        "resolved_address": address,
    }


async def save_customer_profile(state: CallState, name: str, delivery_address: str) -> dict:
    """
    Save/update the caller's name + delivery address (house/apartment
    number and street) and persist it onto `state` and SQLite.

    NOTE: geofencing/vicinity checking is DISABLED for now -- both the
    Shapely polygon check AND the Nominatim geocode network call are
    commented out below. DELIVERY_ZONE_POLYGON in backend_services.py is
    just a placeholder box around Austin, TX, so every real address was
    resolving as "outside the zone", and the live network round-trip to
    Nominatim was adding latency/failure risk mid-call (and contributing to
    the agent looping on "I couldn't understand that"). The address is now
    always saved as given, with no geocoding and no blocking. To re-enable,
    uncomment the geocode + is_within_delivery_zone lines below and wire up
    a real DELIVERY_ZONE_POLYGON for your restaurant's actual location.
    """
    # geo = db.geocode_address(delivery_address)
    # in_zone = db.is_within_delivery_zone(geo["latitude"], geo["longitude"]) if geo else True
    # lat = geo["latitude"] if geo else None
    # lng = geo["longitude"] if geo else None
    in_zone = True
    lat = None
    lng = None

    state.customer_name = name
    state.delivery_address = delivery_address
    state.delivery_lat = lat
    state.delivery_lng = lng
    state.is_in_delivery_zone = in_zone

    await asyncio.to_thread(
        db.upsert_customer,
        phone_number=state.caller_phone,
        name=name,
        address=delivery_address,
        address_lat=lat,
        address_lng=lng,
    )

    return {
        "saved": True,
        "in_delivery_zone": in_zone,
        "resolved_address": delivery_address,
    }


async def finalize_order(state: CallState, confirmed: bool = False) -> dict:
    """
    Confirm and persist the final order once cart + name + a deliverable
    address are all present. Clears the cart on success.

    `confirmed` must be True -- only pass True after you have read the full
    itemized order and subtotal (from `review_current_order`) back to the
    caller out loud and they've explicitly said yes.
    """
    if not confirmed:
        return {
            "placed": False,
            "reason": "not_confirmed",
            "message": (
                "Read the itemized order and subtotal back to the caller, get "
                "an explicit yes, then call finalize_order again with confirmed=true."
            ),
        }
    if not state.cart:
        return {"placed": False, "reason": "empty_cart"}
    if not state.delivery_address:
        return {"placed": False, "reason": "missing_address"}
    # Vicinity/geofencing check is disabled for now (see save_customer_profile) --
    # is_in_delivery_zone is always True, so this never blocks. Left here,
    # commented, for when a real delivery-zone check is wired back in.
    # if state.is_in_delivery_zone is False:
    #     return {"placed": False, "reason": "outside_delivery_zone"}

    items_payload = [item.__dict__ for item in state.cart]
    order_total = round(
        sum(item["quantity"] * item["unit_price"] for item in items_payload), 2
    )

    order_id = await asyncio.to_thread(
        db.record_order,
        phone_number=state.caller_phone,
        items=items_payload,
        order_total=order_total,
    )
    state.cart.clear()

    return {
        "placed": True,
        "order_id": order_id,
        "order_total": order_total,
        "eta_minutes": 35,
    }


async def check_order_status(state: CallState) -> dict:
    """
    Look up the caller's most recent order and its current kitchen status
    (received / accepted / in_progress / shipped), so the agent can answer
    "where's my order?" with the real status instead of guessing.
    """
    order = await asyncio.to_thread(db.get_last_order, state.caller_phone)
    if not order:
        return {"found": False}
    return {
        "found": True,
        "order_id": order["order_id"],
        "status": order["status"],
        "items": order["items"],
        "order_total": order["order_total"],
        "placed_at": order["created_at"],
    }


async def log_off_topic_deflection(state: CallState, topic: str) -> dict:
    """QA bookkeeping: increment the off-topic-redirect counter for this call."""
    state.off_topic_strikes += 1
    logger.info("Off-topic deflection #%d (topic=%r) for caller=%s",
                state.off_topic_strikes, topic, state.caller_phone)
    return {"strikes": state.off_topic_strikes}