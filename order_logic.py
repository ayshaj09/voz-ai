"""
order_logic.py

Pure, framework-agnostic business logic for the restaurant ordering flow.
Every function here takes a `CallState` directly and returns a plain dict --
there is NO import of livekit-agents anywhere in this file. This is what
makes it possible to unit test the entire ordering flow (see
test_tools_mock.py) without installing the voice stack (LiveKit, OpenAI,
faster-whisper, Kokoro) at all.

agent_tools.py wraps each of these in a thin `@function_tool` so the LLM
can call them; that's the ONLY place LiveKit-specific glue lives.

Data access goes through voz_api_client (the vozai app Node/Express +
MongoDB backend, scoped by state.restaurant_id) instead of the old local
SQLite backend_services.py, and through menu_logic (pure in-memory
disambiguation over a per-call cached menu snapshot -- see
`_ensure_menu_cached`) instead of per-tool-call SQL queries.
"""
from __future__ import annotations

import logging

import menu_logic
import voz_api_client as api
from backend_services import CallState, OrderItem

logger = logging.getLogger("order_logic")


async def _ensure_menu_cached(state: CallState) -> list[dict]:
    """Fetch this restaurant's menu once per call and cache it on `state` --
    every subsequent list_menu/search_menu/add_item_to_order/
    get_upsell_suggestions call in the same call reuses this snapshot
    in-memory instead of an HTTP round trip per tool call."""
    if state.menu_items is None:
        state.menu_items = await api.get_menu(state.restaurant_id)
    return state.menu_items


async def get_favorite_order(state: CallState) -> dict:
    """Look up the caller's single most-frequently-ordered item."""
    favorite = await api.get_favorite_item(state.restaurant_id, state.caller_phone)
    if not favorite:
        return {"has_history": False}
    return {"has_history": True, **favorite}


async def add_item_to_order(
    state: CallState,
    item_name: str,
    quantity: int = 1,
    special_instructions: str = "",
    size: str = "",
) -> dict:
    """
    Add a menu item (with quantity/notes) to the in-progress cart. Resolves
    the name (and, for multi-size items, the size) against the real menu --
    rejects items that aren't on the menu instead of silently accepting
    anything the caller (or the LLM) says, and attaches the real price so
    `finalize_order` totals correctly instead of guessing.

    Many items (pizzas, wings, bottled drinks) come in several flavors and/or
    sizes. If `item_name`/`size` don't pin down exactly one row,
    resolve_menu_item reports that instead of picking one -- the caller
    must be asked to choose (see reason "needs_size"/"needs_flavor" below).
    """
    rows = await _ensure_menu_cached(state)
    result = menu_logic.resolve_menu_item(rows, item_name, size)
    status = result["status"]

    if status == "not_found":
        return {
            "added": False,
            "reason": "not_on_menu",
            "message": f"'{item_name}' isn't on the menu.",
            "suggestions": [item["name"] for item in result["suggestions"]],
        }

    if status == "ambiguous":
        if result["reason"] == "needs_size":
            return {
                "added": False,
                "reason": "needs_size",
                "message": f"Ask which size of {result['variant_group']} the caller wants.",
                "options": [
                    {"size": o["size"], "name": o["name"], "price": o["price"]}
                    for o in result["options"]
                ],
            }
        return {
            "added": False,
            "reason": "needs_flavor",
            "message": "Ask which flavor the caller wants.",
            "options": result["options"],
        }

    menu_item = result["item"]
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
    """Return the current available menu, optionally filtered to one category,
    grouped by flavor with size/price options nested underneath (see
    menu_logic.group_menu_for_voice) so a browsing question surfaces flavors
    and their size choices instead of one row per size."""
    rows = await _ensure_menu_cached(state)
    filtered = menu_logic.filter_by_category(rows, category or None)
    return {"items": menu_logic.group_menu_for_voice(filtered)}


async def search_menu(state: CallState, query: str) -> dict:
    """Local keyword retrieval over the menu (see menu_logic.search_menu) --
    one result per flavor, for open-ended questions like "anything with
    olives?" or "do you have wings?" instead of the agent guessing from
    memory."""
    rows = await _ensure_menu_cached(state)
    results = menu_logic.search_menu(rows, query)
    return {"results": results}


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
    rows = await _ensure_menu_cached(state)
    cart_categories = set()
    for cart_item in state.cart:
        mi = menu_logic.get_menu_item(rows, cart_item.name)
        if mi:
            cart_categories.add(mi["category"])

    wanted_categories = [c for c in ("Drinks", "Desserts") if c not in cart_categories]
    if not wanted_categories:
        return {"suggestions": []}

    suggestions = [
        item
        for category in wanted_categories
        for item in menu_logic.filter_by_category(rows, category)
    ]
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
    # geo = backend_services.geocode_address(address)
    # if geo is None:
    #     return {"resolved": False, "message": "Could not resolve that address."}
    # in_zone = backend_services.is_within_delivery_zone(geo["latitude"], geo["longitude"])
    return {
        "resolved": True,
        "in_delivery_zone": True,
        "resolved_address": address,
    }


# Generic filler an LLM might reach for when a caller didn't clearly state a
# name ("the customer", "guest", etc) -- reject these rather than saving a
# fabricated name, which was silently happening before this check existed.
_PLACEHOLDER_NAMES = {
    "customer", "guest", "unknown", "n/a", "na", "anonymous", "test", "caller",
    "the customer", "valued customer", "sir", "ma'am",
}


def _looks_like_placeholder_name(name: str) -> bool:
    cleaned = " ".join(name.strip().lower().split())
    return not cleaned or cleaned in _PLACEHOLDER_NAMES or len(cleaned) < 2


def _looks_like_incomplete_address(address: str) -> bool:
    """
    Heuristic check that an address has *something* resembling a house/
    apartment number, a street name, and a city/colony/neighborhood --
    without this, a caller mumbling half an address (or the LLM padding a
    partial one) was being accepted and saved as-is. Not a real geocoder:
    just requires a digit (the house/apt number) plus at least 3 more words
    (street name + city/colony), which a genuine full address always has.
    """
    cleaned = address.strip()
    if not cleaned:
        return True
    has_number = any(ch.isdigit() for ch in cleaned)
    word_count = len([w for w in cleaned.replace(",", " ").split() if w])
    return not has_number or word_count < 4


def _speakable_order_code(mongo_order_id: str) -> str:
    """
    Turn a 24-char hex Mongo ObjectId into a plain 6-digit number that's
    actually sayable over the phone. Deterministic (hashes the id, doesn't
    generate/store a separate code), so a caller reading back "order number
    482 617" can still be traced to the real order if support ever needs to
    look it up: same id in -> same code out, always.
    """
    return str(int(mongo_order_id[-8:], 16) % 1_000_000).zfill(6)


async def save_customer_profile(state: CallState, name: str, delivery_address: str) -> dict:
    """
    Save/update the caller's name + delivery address (house/apartment
    number, street, and city or colony/neighborhood) and persist it onto
    `state` and MongoDB (via voz_api_client), scoped to this restaurant.
    Rejects a missing/placeholder name or an address that's clearly missing
    a piece (see reason "invalid_name"/"incomplete_address") instead of
    saving something fabricated or partial.

    NOTE: geofencing/vicinity checking is DISABLED for now -- see
    check_delivery_zone's docstring for why. The address is saved as given,
    with no geocoding and no blocking.
    """
    if _looks_like_placeholder_name(name):
        return {
            "saved": False,
            "reason": "invalid_name",
            "message": "That isn't a real name -- ask the caller for their name again.",
        }
    if _looks_like_incomplete_address(delivery_address):
        return {
            "saved": False,
            "reason": "incomplete_address",
            "message": (
                "That address looks incomplete -- ask the caller for the house/"
                "apartment number, street name, AND city or colony/neighborhood."
            ),
        }

    in_zone = True
    lat = None
    lng = None

    state.customer_name = name
    state.delivery_address = delivery_address
    state.delivery_lat = lat
    state.delivery_lng = lng
    state.is_in_delivery_zone = in_zone

    await api.upsert_customer(
        state.restaurant_id,
        state.caller_phone,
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

    Persists immediately via voz_api_client.post_order (not deferred to call
    end) so the order is durable even if the call/worker drops right after
    this -- see voz_api_client.py's module docstring for why this means the
    persisted CallLog's transcript ends up empty for calls that placed an
    order (the full transcript is still captured locally, see
    call_visualizer.py).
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
    # Belt-and-suspenders behind save_customer_profile's own validation --
    # a real name/address must have been saved via that tool, not left blank
    # or a placeholder (this is what let a call finalize with a made-up name
    # before this check existed).
    if not state.customer_name or _looks_like_placeholder_name(state.customer_name):
        return {"placed": False, "reason": "missing_name"}
    if not state.delivery_address or _looks_like_incomplete_address(state.delivery_address):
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

    posted = await api.post_order(
        state.restaurant_id,
        state.caller_phone,
        items_payload,
        order_total,
    )
    state.order_finalized = True
    # So call_visualizer.py's close hook can backfill duration/transcript
    # onto this exact CallLog at true call end, instead of it staying
    # permanently empty -- see voz_api_client.py's module docstring.
    state.call_log_id = posted["call_log_id"]
    state.cart.clear()

    return {
        "placed": True,
        # A 24-char Mongo ObjectId is unspeakable ("six a six eight eight d a
        # one d zero..."). Derive a short, spoken-friendly number instead --
        # deterministic (not stored separately), so the real id can still be
        # found from it if support ever needs to reconcile the two.
        "order_id": _speakable_order_code(posted["order_id"]),
        "order_total": order_total,
        "eta_minutes": 35,
    }


async def check_order_status(state: CallState) -> dict:
    """
    Look up the caller's most recent order and its current kitchen status,
    so the agent can answer "where's my order?" with the real status instead
    of guessing.
    """
    order = await api.get_order_status(state.restaurant_id, state.caller_phone)
    if not order:
        return {"found": False}
    return {
        "found": True,
        # Same speakable transform as finalize_order -- a caller asking
        # "what's my order status" would otherwise get the raw, unspeakable
        # Mongo id read back to them here too.
        "order_id": _speakable_order_code(order["order_id"]),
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
