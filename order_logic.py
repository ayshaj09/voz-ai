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
    """Return the current cart contents, e.g. to read back for confirmation."""
    return {"cart": [item.__dict__ for item in state.cart]}


async def check_delivery_zone(state: CallState, address: str) -> dict:
    """
    Quick "do you deliver to me?" check: geocode + local Shapely polygon test,
    without persisting anything to the customer's profile yet.
    """
    geo = db.geocode_address(address)
    if geo is None:
        return {"resolved": False, "message": "Could not resolve that address."}
    in_zone = db.is_within_delivery_zone(geo["latitude"], geo["longitude"])
    return {
        "resolved": True,
        "in_delivery_zone": in_zone,
        "resolved_address": geo["display_name"],
    }


async def save_customer_profile(state: CallState, name: str, delivery_address: str) -> dict:
    """
    Save/update the caller's name + delivery address, geocode it, run the
    local geofencing check, and persist the result onto `state` and SQLite.
    """
    geo = db.geocode_address(delivery_address)
    if geo is None:
        return {
            "saved": False,
            "reason": "could_not_geocode",
            "message": (
                "Could not pinpoint that address. Ask the caller to repeat it, "
                "including street number, city, and zip code."
            ),
        }

    in_zone = db.is_within_delivery_zone(geo["latitude"], geo["longitude"])
    distance_km = db.distance_from_restaurant_km(geo["latitude"], geo["longitude"])

    state.customer_name = name
    state.delivery_address = delivery_address
    state.delivery_lat = geo["latitude"]
    state.delivery_lng = geo["longitude"]
    state.is_in_delivery_zone = in_zone

    db.upsert_customer(
        phone_number=state.caller_phone,
        name=name,
        address=delivery_address,
        address_lat=geo["latitude"],
        address_lng=geo["longitude"],
    )

    return {
        "saved": True,
        "in_delivery_zone": in_zone,
        "approx_distance_km": round(distance_km, 2),
        "resolved_address": geo["display_name"],
    }


async def finalize_order(state: CallState) -> dict:
    """
    Confirm and persist the final order once cart + name + a deliverable
    address are all present. Clears the cart on success.
    """
    if not state.cart:
        return {"placed": False, "reason": "empty_cart"}
    if not state.delivery_address:
        return {"placed": False, "reason": "missing_address"}
    if state.is_in_delivery_zone is False:
        return {"placed": False, "reason": "outside_delivery_zone"}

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


async def log_off_topic_deflection(state: CallState, topic: str) -> dict:
    """QA bookkeeping: increment the off-topic-redirect counter for this call."""
    state.off_topic_strikes += 1
    logger.info("Off-topic deflection #%d (topic=%r) for caller=%s",
                state.off_topic_strikes, topic, state.caller_phone)
    return {"strikes": state.off_topic_strikes}
