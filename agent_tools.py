"""
agent_tools.py

OpenAI-facing tool declarations for the restaurant ordering agent.

*** A note on API version ***
LiveKit Agents >=1.0 replaced the older `llm.FunctionContext` /
`@llm.ai_callable` pattern with the `@function_tool` decorator (see the
official v0->v1 migration guide: a function decorated with `@function_tool`
IS the tool -- there's no separate FunctionContext class to register it in
anymore). Gemini 3 Flash sees the exact same thing either way: the decorator
inspects each function's type hints + docstring and turns them into the
OpenAPI/JSON-schema-shaped tool declaration Gemini's function-calling API
expects (name, description, parameters with types). This file uses the
current, non-deprecated API so it won't break on install.

Every tool here is a thin wrapper: all real logic lives in order_logic.py
(zero LiveKit dependency, independently unit-testable). That split is what
lets test_tools_mock.py exercise the entire ordering + geofencing flow
without installing the voice stack.
"""
from __future__ import annotations

from livekit.agents import RunContext, function_tool

import order_logic
from backend_services import CallState

__all__ = ["ALL_TOOLS"]

# How long the session must sit idle before a tool speaks a filler line --
# short enough to mask a noticeably slow DB round trip, long enough that
# fast/cached lookups never trigger it.
_FILLER_DELAY = 0.7


@function_tool
async def get_favorite_order(context: RunContext[CallState]) -> dict:
    """
    Look up the caller's single most-frequently-ordered item from their
    local order history. Use this to proactively suggest a "usual order"
    shortcut, or when the caller asks "what do I usually get?".
    """
    async with context.with_filler("Let me pull that up.", delay=_FILLER_DELAY):
        return await order_logic.get_favorite_order(context.userdata)


@function_tool
async def list_menu(context: RunContext[CallState], category: str = "") -> dict:
    """
    Look up the real, current menu, grouped by flavor with each flavor's
    size/price options nested underneath (e.g. Pepperoni Pizza -> Small
    $10.99 / Medium $12.99 / Large $14.99). Call this whenever the caller
    asks what's available in a category, or asks for a price -- never guess
    or invent an item name, flavor, size, or price.

    Args:
        category: Optional filter, e.g. "Pizza", "Drinks", "Sides", "Desserts".
                  Leave blank to get the full menu.
    """
    return await order_logic.list_menu(context.userdata, category)


@function_tool
async def search_menu(context: RunContext[CallState], query: str) -> dict:
    """
    Search the menu for anything matching free-text, e.g. "anything with
    olives", "do you have wings", "gluten free options". Use this for
    open-ended browsing questions instead of `list_menu` when the caller
    isn't naming an exact category -- never answer from memory or guess
    what's available.

    Args:
        query: Free-text description of what the caller is asking about.
    """
    return await order_logic.search_menu(context.userdata, query)


@function_tool
async def add_item_to_order(
    context: RunContext[CallState],
    item_name: str,
    quantity: int = 1,
    special_instructions: str = "",
    size: str = "",
) -> dict:
    """
    Add a menu item to the caller's in-progress order. The name (and size,
    for multi-size items) is checked against the real menu:

    - reason "not_on_menu": read back the returned `suggestions` rather than
      adding something that doesn't exist.
    - reason "needs_size": the flavor exists in more than one size (e.g.
      pizzas, wings, bottled drinks). Ask the caller which size, reading out
      the `options` (each with its size and price), then call this again
      with `size` set (or with the size spoken as part of `item_name`, e.g.
      "large pepperoni pizza").
    - reason "needs_flavor": the request matched more than one flavor (e.g.
      caller just said "pizza"). Ask which flavor using the `options`
      returned (each a flavor with its category and size choices), then call
      this again with a specific flavor.

    Args:
        item_name: The menu item name, e.g. "pepperoni pizza" or "large
            pepperoni pizza" if the caller already gave a size.
        quantity: How many of this item to add. Defaults to 1.
        special_instructions: Modifications, e.g. "extra spicy, no onions".
        size: The size the caller wants, e.g. "Large", "20oz Bottle", if
            known. Leave blank if the caller hasn't said one yet or the item
            has only one size.
    """
    return await order_logic.add_item_to_order(
        context.userdata, item_name, quantity, special_instructions, size
    )


@function_tool
async def remove_item_from_order(context: RunContext[CallState], item_name: str) -> dict:
    """Remove a previously added item from the caller's in-progress order by name."""
    return await order_logic.remove_item_from_order(context.userdata, item_name)


@function_tool
async def review_current_order(context: RunContext[CallState]) -> dict:
    """Return the current in-progress cart (including each item's `description`)
    plus its subtotal, so both can be read back to the caller for confirmation."""
    return await order_logic.review_current_order(context.userdata)


@function_tool
async def get_upsell_suggestions(context: RunContext[CallState]) -> dict:
    """
    Get a drink and/or dessert suggestion the caller hasn't already ordered.
    Call this once the cart has at least one food item, then offer ONE of the
    returned suggestions in a single low-pressure sentence. Never ask twice
    if declined, and skip this entirely if `suggestions` comes back empty.
    """
    async with context.with_filler("One sec.", delay=_FILLER_DELAY):
        return await order_logic.get_upsell_suggestions(context.userdata)


@function_tool
async def check_delivery_zone(context: RunContext[CallState], address: str) -> dict:
    """
    Look up/resolve a given address, WITHOUT saving it to the customer's
    profile yet. Use this for a quick "do you deliver to me?" question
    before collecting full order details. (Vicinity/zone checking is
    currently disabled -- this always reports deliverable.)

    Args:
        address: Free-text address, e.g. "123 Main St, Austin, TX 78701".
    """
    return await order_logic.check_delivery_zone(context.userdata, address)


@function_tool
async def save_customer_profile(
    context: RunContext[CallState],
    name: str,
    delivery_address: str,
) -> dict:
    """
    Save the caller's name and delivery address for this order. Ask for the
    caller's actual name (never guess or default to something like
    "customer") and their full delivery address -- house/apartment number,
    street name, AND city or colony/neighborhood name. Do not ask for state
    or zip. Vicinity/delivery-zone checking is currently disabled, so a
    complete address is accepted as given.

    If this returns `saved: false`, do NOT treat the profile as saved --
    reason "invalid_name" means ask the caller for their name again; reason
    "incomplete_address" means the address is missing a piece (house/apt
    number, street, or city/colony) -- ask for what's missing and call this
    again.

    Args:
        name: The customer's actual name, as they gave it. Never invent one.
        delivery_address: Free-text delivery address including house/apartment
            number, street name, and city or colony/neighborhood, e.g.
            "123 Main St, Downtown" or "House 12, Street 5, G-9 Islamabad".
    """
    async with context.with_filler("Got it, one moment.", delay=_FILLER_DELAY):
        return await order_logic.save_customer_profile(context.userdata, name, delivery_address)


@function_tool
async def finalize_order(context: RunContext[CallState], confirmed: bool = False) -> dict:
    """
    Confirm and place the final order once the caller has confirmed all
    items, their real name, and a complete deliverable address. Persists the
    order to order_history and returns a confirmation summary (order id,
    total, ETA).

    reason "missing_name"/"missing_address" means `save_customer_profile`
    hasn't successfully saved a real name/complete address yet -- go collect
    it (for real, not a guess) and call `save_customer_profile` before
    retrying this.

    Args:
        confirmed: Only pass True after you've called `review_current_order`,
            read the itemized order and subtotal back out loud, and the
            caller has explicitly said yes. Passing False (or omitting this)
            returns a reminder to do that instead of placing the order.
    """
    async with context.with_filler("Placing that now.", delay=_FILLER_DELAY):
        return await order_logic.finalize_order(context.userdata, confirmed)


@function_tool
async def check_order_status(context: RunContext[CallState]) -> dict:
    """
    Look up the caller's most recent order and its current kitchen status
    (received, accepted, in_progress, or shipped). Use this whenever a
    caller asks about an existing order instead of guessing at a status.
    """
    return await order_logic.check_order_status(context.userdata)


@function_tool
async def log_off_topic_deflection(context: RunContext[CallState], topic: str) -> dict:
    """
    Internal bookkeeping tool. Call this silently (never mention it to the
    caller) whenever you redirect the caller back to their order after
    off-topic small talk or background noise, so repeated drift can be
    reviewed for QA.

    Args:
        topic: A short label for what the caller went off-topic about.
    """
    return await order_logic.log_off_topic_deflection(context.userdata, topic)


ALL_TOOLS = [
    get_favorite_order,
    list_menu,
    search_menu,
    add_item_to_order,
    remove_item_from_order,
    review_current_order,
    get_upsell_suggestions,
    check_delivery_zone,
    save_customer_profile,
    finalize_order,
    check_order_status,
    log_off_topic_deflection,
]
