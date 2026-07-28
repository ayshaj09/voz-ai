"""
voz_api_client.py

Async HTTP client for the vozai app Node/Express + MongoDB backend, replacing
backend_services.py's local SQLite access. Every function here reshapes the
Node API's response into the exact dict shape the old SQLite-backed
functions used to return, so order_logic.py's call sites needed no changes
to their surrounding logic -- only which module they call.

The voice agent is a service client, not a logged-in admin -- every request
carries `restaurant_id` explicitly (there's no admin JWT/session to derive
it from) and authenticates via a shared secret header, matching the
`requireAgentSecret` middleware on the Node side.
"""
from __future__ import annotations

import os
import re
import subprocess
from pathlib import Path
from typing import Any, Optional

import httpx


def _default_api_base_url() -> str:
    """
    `localhost` doesn't bridge WSL -> Windows: if this process (and thus
    Kokoro/Whisper, per the WSL-filesystem-performance notes elsewhere in
    this repo) is running inside WSL while the vozai app Node server runs as
    a native Windows process (the common setup -- Node started from a
    Windows terminal, `npm run dev`), `http://localhost:5000` from inside
    WSL resolves to WSL's own loopback, not the Windows host, and every
    voz_api_client call fails with a connection error.

    Only kicks in when VOZAI_API_BASE_URL isn't explicitly set -- an
    explicit value (e.g. a real deployed API, or Node also running inside
    WSL) always wins verbatim, no magic. When it does kick in, the fix is
    the default route's gateway IP (WSL2's virtual switch, which routes to
    the Windows host) -- NOT /etc/resolv.conf's "nameserver" line, which
    looks similar but is a DNS-only proxy address (10.255.255.254 in
    testing) that refuses plain TCP connections; confirmed by actually
    curling both rather than assuming. The gateway IP is re-assigned by WSL
    on every start, so reading it at runtime (rather than hardcoding it in
    .env) is what keeps this correct across reboots.
    """
    is_wsl = "microsoft" in Path("/proc/sys/kernel/osrelease").read_text().lower() if Path(
        "/proc/sys/kernel/osrelease"
    ).exists() else False
    if not is_wsl:
        return "http://localhost:5000/api"
    try:
        output = subprocess.run(
            ["ip", "route", "show", "default"],
            capture_output=True, text=True, timeout=2, check=True,
        ).stdout
        match = re.search(r"default via (\d+\.\d+\.\d+\.\d+)", output)
        if match:
            return f"http://{match.group(1)}:5000/api"
    except (subprocess.SubprocessError, OSError):
        pass
    return "http://localhost:5000/api"


# NOT read at import time on purpose. main.py/web_server.py both do
# `import voz_api_client` before their `load_dotenv()` call (import
# statements are conventionally grouped at the top of a file, load_dotenv()
# after) -- a module-level `os.environ.get(...)` here would permanently bake
# in an empty secret/URL from before .env was ever loaded, since Python only
# runs a module's top-level code once and caches the result. This bit us in
# testing: every call silently sent an empty x-agent-secret header and Node
# correctly 401'd. Reading the env lazily, on first actual request rather
# than at import, makes this correct regardless of import order.
_client: httpx.AsyncClient | None = None


def _get_client() -> httpx.AsyncClient:
    global _client
    if _client is None:
        env_base_url = os.environ.get("VOZAI_API_BASE_URL", "").strip()
        base_url = env_base_url or _default_api_base_url()
        secret = os.environ.get("AGENT_SERVICE_SECRET", "")
        _client = httpx.AsyncClient(
            base_url=base_url,
            headers={"x-agent-secret": secret},
            timeout=httpx.Timeout(5.0, connect=3.0),
        )
    return _client


def _iso_or_none(value: Any) -> Optional[str]:
    return str(value) if value else None


# ---------------------------------------------------------------------------
# Restaurants (tenant list)
# ---------------------------------------------------------------------------
async def list_restaurants() -> list[dict]:
    """Every registered restaurant as [{"id": str, "name": str}, ...] -- used
    by web_server.py's /api/restaurants proxy for the dev/testing simulator's
    restaurant picker (see web/index.html)."""
    resp = await _get_client().get("/agent/restaurants")
    resp.raise_for_status()
    return resp.json()


async def get_restaurant(restaurant_id: str) -> Optional[dict]:
    """{"id": str, "name": str} for one restaurant, or None -- used by
    main.py's entrypoint() to greet callers as the correct restaurant
    instead of a hardcoded name."""
    resp = await _get_client().get("/agent/restaurant", params={"restaurantId": restaurant_id})
    resp.raise_for_status()
    return resp.json()


# ---------------------------------------------------------------------------
# Menu
# ---------------------------------------------------------------------------
async def get_menu(restaurant_id: str) -> list[dict]:
    """In-stock menu (including flavor/size variants) for this restaurant,
    reshaped to the old SQLite menu_items row shape that menu_logic.py
    operates on."""
    resp = await _get_client().get("/agent/menu", params={"restaurantId": restaurant_id})
    resp.raise_for_status()
    items = resp.json()
    return [
        {
            "name": item["name"],
            "category": item["category"],
            "price": item["price"],
            "description": item.get("description", ""),
            "variant_group": item.get("variantGroup", ""),
            "size": item.get("size", ""),
        }
        for item in items
    ]


# ---------------------------------------------------------------------------
# Customer profile
# ---------------------------------------------------------------------------
async def get_customer_profile(restaurant_id: str, phone_number: str) -> Optional[dict]:
    resp = await _get_client().get(
        "/agent/customer", params={"restaurantId": restaurant_id, "phone": phone_number}
    )
    resp.raise_for_status()
    doc = resp.json()
    if not doc:
        return None
    return {
        "phone_number": doc.get("phone", phone_number),
        "name": doc.get("name") or None,
        "address": doc.get("address") or None,
        "address_lat": doc.get("addressLat"),
        "address_lng": doc.get("addressLng"),
    }


async def upsert_customer(
    restaurant_id: str,
    phone_number: str,
    name: Optional[str] = None,
    address: Optional[str] = None,
    address_lat: Optional[float] = None,
    address_lng: Optional[float] = None,
) -> dict:
    """Partial update -- only fields that are not None are sent, matching the
    old SQLite COALESCE upsert semantics (Node's handler only touches keys
    that are present in the request body)."""
    payload: dict[str, Any] = {"restaurantId": restaurant_id, "phone": phone_number}
    if name is not None:
        payload["name"] = name
    if address is not None:
        payload["address"] = address
    if address_lat is not None:
        payload["addressLat"] = address_lat
    if address_lng is not None:
        payload["addressLng"] = address_lng

    resp = await _get_client().post("/agent/customer", json=payload)
    resp.raise_for_status()
    doc = resp.json()
    return {
        "phone_number": doc.get("phone", phone_number),
        "name": doc.get("name") or None,
        "address": doc.get("address") or None,
        "address_lat": doc.get("addressLat"),
        "address_lng": doc.get("addressLng"),
    }


# ---------------------------------------------------------------------------
# Order history
# ---------------------------------------------------------------------------
def _order_doc_to_row(doc: dict) -> dict:
    return {
        "order_id": doc["_id"],
        "phone_number": doc.get("customerPhone", ""),
        "order_total": doc.get("totalAmount", 0.0),
        "status": doc.get("status", ""),
        "created_at": _iso_or_none(doc.get("createdAt")),
        "items": [
            {
                "name": i.get("name", ""),
                "quantity": i.get("quantity", 1),
                "notes": i.get("specialInstructions", ""),
            }
            for i in doc.get("items", [])
        ],
    }


async def get_last_order(restaurant_id: str, phone_number: str) -> Optional[dict]:
    resp = await _get_client().get(
        "/agent/last-order", params={"restaurantId": restaurant_id, "phone": phone_number}
    )
    resp.raise_for_status()
    doc = resp.json()
    return _order_doc_to_row(doc) if doc else None


async def get_order_status(restaurant_id: str, phone_number: str) -> Optional[dict]:
    resp = await _get_client().get(
        "/agent/order-status", params={"restaurantId": restaurant_id, "phone": phone_number}
    )
    resp.raise_for_status()
    doc = resp.json()
    return _order_doc_to_row(doc) if doc else None


async def get_favorite_item(restaurant_id: str, phone_number: str) -> Optional[dict]:
    resp = await _get_client().get(
        "/agent/favorite-item", params={"restaurantId": restaurant_id, "phone": phone_number}
    )
    resp.raise_for_status()
    doc = resp.json()
    if not doc:
        return None
    return {
        "name": doc["name"],
        "order_count": doc["orderCount"],
        "total_quantity": doc["totalQuantity"],
    }


# ---------------------------------------------------------------------------
# Call-end webhook (POST /api/webhooks/livekit-call-end) + backfill
#
# Three functions, by design (see order_logic.finalize_order / call_visualizer
# .CallTranscriptLogger._on_close):
#   - `post_order`: called immediately when an order is finalized mid-call,
#     so the order is durable right away (survives a worker crash before the
#     call ends) and gets a real Mongo order id back. Sent WITHOUT a
#     transcript (empty on the Node side initially) to avoid a second
#     webhook call double-creating a CallLog at true call end -- but the
#     CallLog id it returns is kept (see call_log_id) so it isn't a
#     permanent gap.
#   - `update_call_log`: called once, at true call end, when an order WAS
#     finalized -- backfills the real duration/transcript onto that exact
#     CallLog. Confirmed in production testing that skipping this (the
#     original design) left every order-bearing CallLog's transcript
#     permanently empty -- exactly the calls anyone actually cares about.
#   - `post_call_end_no_order`: called once, at true call end, when NO order
#     was finalized during the call -- creates a fresh CallLog with the
#     full transcript (there's nothing to backfill).
# Either way, every call ends up with both its business data (order, if any)
# and its full transcript durably stored -- never a double-created CallLog,
# never a permanently-empty transcript.
# ---------------------------------------------------------------------------
async def post_order(
    restaurant_id: str,
    phone_number: str,
    items: list[dict],
    order_total: float,
) -> dict:
    """items: [{"name","quantity","notes","unit_price","description"}, ...]
    (OrderItem.__dict__ shape). Returns {"order_id": str, "call_log_id": str}
    -- the caller (order_logic.finalize_order) hangs onto call_log_id so
    call_visualizer.py can backfill duration/transcript onto this exact
    CallLog at true call end via update_call_log(), instead of the
    transcript staying permanently empty (see this module's docstring on
    why the webhook is posted early, transcript-less, in the first place)."""
    payload = {
        "restaurantId": restaurant_id,
        "customerPhone": phone_number,
        "status": "completed",
        "order": {
            "items": [
                {
                    "name": item["name"],
                    "quantity": item["quantity"],
                    "unitPrice": item["unit_price"],
                    "specialInstructions": item.get("notes", ""),
                }
                for item in items
            ],
            "totalAmount": order_total,
        },
    }
    resp = await _get_client().post("/webhooks/livekit-call-end", json=payload)
    resp.raise_for_status()
    data = resp.json()
    return {"order_id": data["order"]["_id"], "call_log_id": data["callLog"]["_id"]}


async def update_call_log(
    restaurant_id: str,
    call_log_id: str,
    duration_seconds: float,
    transcript: list[dict],
) -> None:
    """Backfill duration/transcript onto a CallLog that post_order created
    earlier in the same call with an empty transcript. transcript shape:
    [{"role": "customer"|"agent", "text": str, "timestampSeconds": float}, ...]"""
    resp = await _get_client().patch(
        f"/agent/call/{call_log_id}",
        json={
            "restaurantId": restaurant_id,
            "durationSeconds": duration_seconds,
            "transcript": transcript,
        },
    )
    resp.raise_for_status()


async def post_call_end_no_order(
    restaurant_id: str,
    phone_number: str,
    duration_seconds: float,
    transcript: list[dict],
) -> None:
    """transcript: [{"role": "customer"|"agent", "text": str, "timestampSeconds": float}, ...]"""
    payload = {
        "restaurantId": restaurant_id,
        "customerPhone": phone_number,
        "durationSeconds": duration_seconds,
        "status": "completed",
        "transcript": transcript,
    }
    resp = await _get_client().post("/webhooks/livekit-call-end", json=payload)
    resp.raise_for_status()


async def aclose() -> None:
    if _client is not None:
        await _client.aclose()
