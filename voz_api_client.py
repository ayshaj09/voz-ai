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
from typing import Any, Optional

import httpx

VOZAI_API_BASE_URL = os.environ.get("VOZAI_API_BASE_URL", "http://localhost:5000/api")
AGENT_SERVICE_SECRET = os.environ.get("AGENT_SERVICE_SECRET", "")

_client = httpx.AsyncClient(
    base_url=VOZAI_API_BASE_URL,
    headers={"x-agent-secret": AGENT_SERVICE_SECRET},
    timeout=httpx.Timeout(5.0, connect=3.0),
)


def _iso_or_none(value: Any) -> Optional[str]:
    return str(value) if value else None


# ---------------------------------------------------------------------------
# Menu
# ---------------------------------------------------------------------------
async def get_menu(restaurant_id: str) -> list[dict]:
    """In-stock menu (including flavor/size variants) for this restaurant,
    reshaped to the old SQLite menu_items row shape that menu_logic.py
    operates on."""
    resp = await _client.get("/agent/menu", params={"restaurantId": restaurant_id})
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
    resp = await _client.get(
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

    resp = await _client.post("/agent/customer", json=payload)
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
    resp = await _client.get(
        "/agent/last-order", params={"restaurantId": restaurant_id, "phone": phone_number}
    )
    resp.raise_for_status()
    doc = resp.json()
    return _order_doc_to_row(doc) if doc else None


async def get_order_status(restaurant_id: str, phone_number: str) -> Optional[dict]:
    resp = await _client.get(
        "/agent/order-status", params={"restaurantId": restaurant_id, "phone": phone_number}
    )
    resp.raise_for_status()
    doc = resp.json()
    return _order_doc_to_row(doc) if doc else None


async def get_favorite_item(restaurant_id: str, phone_number: str) -> Optional[dict]:
    resp = await _client.get(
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
# Call-end webhook (POST /api/webhooks/livekit-call-end)
#
# Two call sites, by design (see order_logic.finalize_order / call_visualizer
# .CallTranscriptLogger._on_close):
#   - `post_order`: called immediately when an order is finalized mid-call,
#     so the order is durable right away (survives a worker crash before the
#     call ends) and gets a real Mongo order id back. Sent WITHOUT a
#     transcript (that field is optional on the Node side) to avoid a second
#     webhook call double-creating a CallLog at true call end.
#   - `post_call_end_no_order`: called once, at true call end, ONLY if no
#     order was finalized during the call -- carries the full transcript.
# A call that placed an order therefore has its business data (order, status,
# timing) fully durable, at the cost of that CallLog's transcript field
# being empty; the full transcript for that call still exists locally via
# CallTranscriptLogger's JSONL file.
# ---------------------------------------------------------------------------
async def post_order(
    restaurant_id: str,
    phone_number: str,
    items: list[dict],
    order_total: float,
) -> str:
    """items: [{"name","quantity","notes","unit_price","description"}, ...]
    (OrderItem.__dict__ shape). Returns the new Mongo order id (string)."""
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
    resp = await _client.post("/webhooks/livekit-call-end", json=payload)
    resp.raise_for_status()
    return resp.json()["order"]["_id"]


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
    resp = await _client.post("/webhooks/livekit-call-end", json=payload)
    resp.raise_for_status()


async def aclose() -> None:
    await _client.aclose()
