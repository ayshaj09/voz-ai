"""
backend_services.py

Local, zero-paid-dependency helpers that have NOTHING to do with the
restaurant's menu/customer/order data (that all now lives in MongoDB via the
vozai app Node/Express backend -- see voz_api_client.py and menu_logic.py).

What's left here after that migration:
  - CallState / OrderItem: shared per-call state (AgentSession[CallState]
    userdata), unchanged in spirit from before, plus the new fields needed
    for multi-tenancy (restaurant_id) and the deferred-webhook design
    (menu_items cache, order_finalized flag) -- see order_logic.py and
    call_visualizer.py for how these are used.
  - Local, offline geofencing (Shapely Point-in-Polygon) + a free OpenStreetMap
    Nominatim geocoder helper. These are DORMANT, not dead: order_logic.py's
    check_delivery_zone/save_customer_profile intentionally don't call them
    today (DELIVERY_ZONE_POLYGON below is just a placeholder box, and the
    live Nominatim round-trip added mid-call latency/failure risk -- see the
    comments in order_logic.py). Left in place, unchanged, for whenever a
    real delivery-zone polygon is wired up for an actual restaurant location.
"""
from __future__ import annotations

import logging
import math
import time
from dataclasses import dataclass, field
from typing import Optional

import requests
from shapely.geometry import Point, Polygon

logger = logging.getLogger("backend_services")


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
    # Which restaurant (Mongo User _id, as a string) this call belongs to --
    # see main.py's entrypoint() for how this is read from the LiveKit job's
    # dispatch metadata. Every voz_api_client call is scoped by this.
    restaurant_id: str = ""
    customer_name: Optional[str] = None
    delivery_address: Optional[str] = None
    delivery_lat: Optional[float] = None
    delivery_lng: Optional[float] = None
    is_in_delivery_zone: Optional[bool] = None
    cart: list[OrderItem] = field(default_factory=list)
    off_topic_strikes: int = 0
    # Per-call cache of this restaurant's menu (see order_logic._ensure_menu_cached)
    # -- fetched once via voz_api_client.get_menu() and reused by every
    # menu_logic.* call for the rest of the call, instead of an HTTP round
    # trip per tool call.
    menu_items: Optional[list[dict]] = None
    # Set True once finalize_order successfully posts the order to Mongo --
    # tells call_visualizer.CallTranscriptLogger's call-end hook to backfill
    # duration/transcript onto call_log_id below instead of creating a
    # fresh CallLog. See voz_api_client.py's module docstring on post_order/
    # update_call_log/post_call_end_no_order for the full rationale.
    order_finalized: bool = False
    # The CallLog Mongo id post_order() created (transcript-less) -- set by
    # finalize_order, backfilled by call_visualizer.py's close hook.
    call_log_id: Optional[str] = None
