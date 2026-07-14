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

import logging

import backend_services as db
from backend_services import CallState, OrderItem

logger = logging.getLogger("order_logic")


async def get_favorite_order(state: CallState) -> dict:
    """Look up the caller's single most-frequently-ordered item."""
    favorite = db.get_favorite_item(state.caller_phone)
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
    menu_item = db.get_menu_item(item_name)
    if menu_item is None:
        suggestions = db.search_menu(item_name)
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
        )
    )
    return {"added": True, "cart": [item.__dict__ for item in state.cart]}


async def list_menu(state: CallState, category: str = "") -> dict:
    """Return the current available menu, optionally filtered to one category."""
    items = db.get_menu(category or None)
    return {"items": items}


async def remove_item_from_order(state: CallState, item_name: str) -> dict:
    """Remove a previously added item from the cart by (case-insensitive) name."""
    before = len(state.cart)
    target = item_name.strip().lower()
    state.cart[:] = [item for item in state.cart if item.name.lower() != target]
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
    cart_categories = {
        db.get_menu_item(item.name)["category"]
        for item in state.cart
        if db.get_menu_item(item.name)
    }
    wanted_categories = [c for c in ("Drinks", "Desserts") if c not in cart_categories]
    if not wanted_categories:
        return {"suggestions": []}

    suggestions = []
    for category in wanted_categories:
        suggestions.extend(db.get_menu(category))
    return {"suggestions": suggestions}


async def check_delivery_zone(state: CallState, address: str) -> dict:
    """
    Quick "do you deliver to me?" check, without persisting anything to the
    customer's profile yet.

    NOTE: the local Shapely polygon vicinity check is DISABLED for now --
    DELIVERY_ZONE_POLYGON in backend_services.py is just a placeholder box
    around Austin, TX, so every real address was resolving as "outside the
    zone" and the agent kept looping asking for the address again. Delivery
    is treated as available everywhere until a real polygon (or a proper
    delivery-radius API) is wired up. To re-enable, uncomment the
    is_within_delivery_zone block below.
    """
    geo = db.geocode_address(address)
    if geo is None:
        return {"resolved": False, "message": "Could not resolve that address."}
    # in_zone = db.is_within_delivery_zone(geo["latitude"], geo["longitude"])
    in_zone = True
    return {
        "resolved": True,
        "in_delivery_zone": in_zone,
        "resolved_address": geo["display_name"],
    }


async def save_customer_profile(state: CallState, name: str, delivery_address: str) -> dict:
    """
    Save/update the caller's name + delivery address (house/apartment
    number, street, and city) and persist it onto `state` and SQLite.

    NOTE: the local geofencing/vicinity check is DISABLED for now --
    DELIVERY_ZONE_POLYGON in backend_services.py is just a placeholder box
    around Austin, TX, so every real address was resolving as "outside the
    zone" and the agent kept getting stuck re-asking for the address. We
    still geocode (best-effort) to store lat/lng for later use, but we never
    block or reject on the geofencing check, and a failed geocode no longer
    blocks saving either -- the address is always saved as given. To
    re-enable real vicinity checking, uncomment the is_within_delivery_zone
    line below and wire up a real DELIVERY_ZONE_POLYGON for your
    restaurant's actual location.
    """
    geo = db.geocode_address(delivery_address)

    # in_zone = db.is_within_delivery_zone(geo["latitude"], geo["longitude"]) if geo else True
    in_zone = True

    lat = geo["latitude"] if geo else None
    lng = geo["longitude"] if geo else None

    state.customer_name = name
    state.delivery_address = delivery_address
    state.delivery_lat = lat
    state.delivery_lng = lng
    state.is_in_delivery_zone = in_zone

    db.upsert_customer(
        phone_number=state.caller_phone,
        name=name,
        address=delivery_address,
        address_lat=lat,
        address_lng=lng,
    )

    return {
        "saved": True,
        "in_delivery_zone": in_zone,
        "resolved_address": geo["display_name"] if geo else delivery_address,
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

    order_id = db.record_order(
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
    order = db.get_last_order(state.caller_phone)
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