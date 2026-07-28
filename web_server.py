"""
web_server.py

A tiny local web app so you can *talk to Ava from the browser* instead of the
terminal `console` mode.

It does two things:
  1. Serves web/index.html (the LiveKit voice client).
  2. GET  /api/menu     -> this restaurant's live menu, from the vozai app
                           Node/Express + MongoDB backend (voz_api_client.py).
  3. POST /api/connect  -> mints a short-lived LiveKit access token for the
                           browser AND dispatches the restaurant-ordering agent
                           into a fresh room, so the moment the browser joins,
                           Ava is already there.

Both endpoints take an optional `restaurant_id` (query param on /api/menu,
body/query field on /api/connect), falling back to DEFAULT_RESTAURANT_ID when
omitted -- see web/index.html's `?restaurant_id=` URL param passthrough for
how to point a test call at a specific (non-default) restaurant. /api/connect
passes it through as LiveKit agent-dispatch metadata, which main.py's
entrypoint() reads back to scope every menu/customer/order call.

Note: the dev-only "kitchen board" (/api/kitchen/orders, web/kitchen.html)
that used to read the old local SQLite DB has been retired -- restaurant
staff now use the real admin dashboard's Orders/Kitchen page (vozai app's
React frontend), which is tenant-scoped and shows the same MongoDB data this
agent now writes to.

How it fits together
--------------------
    Terminal 1:  python main.py dev        # the agent worker (joins on dispatch)
    Terminal 2:  python web_server.py       # this server, on http://localhost:8000
    Browser:     http://localhost:8000      # click "Start call", allow the mic

The agent worker registers with your LiveKit Cloud project using the same
LIVEKIT_* creds in .env; this server dispatches `agent_name` (below) into each
new room, which is exactly how a real SIP call would reach it.
"""
from __future__ import annotations

import json
import os
import secrets

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from livekit import api

import voz_api_client

load_dotenv()

# Must match WorkerOptions(agent_name=...) in main.py, or the dispatch below
# will target an agent name no worker is listening for.
AGENT_NAME = os.environ.get("AGENT_NAME", "restaurant-ordering-agent")

LIVEKIT_URL = os.environ.get("LIVEKIT_URL", "")
LIVEKIT_API_KEY = os.environ.get("LIVEKIT_API_KEY", "")
LIVEKIT_API_SECRET = os.environ.get("LIVEKIT_API_SECRET", "")
DEFAULT_RESTAURANT_ID = os.environ.get("DEFAULT_RESTAURANT_ID", "")

HERE = os.path.dirname(os.path.abspath(__file__))
WEB_DIR = os.path.join(HERE, "web")

app = FastAPI(title="Ava — Restaurant Voice Agent")

# Allow the page to call the API even if it was opened as a file:// or from a
# different dev-server port (e.g. VS Code Live Server). No credentials are used,
# so a wildcard origin is safe here.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


def _resolve_restaurant_id(restaurant_id: str | None) -> str:
    resolved = restaurant_id or DEFAULT_RESTAURANT_ID
    if not resolved:
        raise HTTPException(
            status_code=400,
            detail="No restaurant_id given and DEFAULT_RESTAURANT_ID is not set in .env.",
        )
    return resolved


class ConnectResponse(BaseModel):
    url: str
    token: str
    room: str
    identity: str


@app.get("/api/restaurants")
async def restaurants() -> JSONResponse:
    """Every registered restaurant, for web/index.html's restaurant picker.
    Proxies voz_api_client (which holds AGENT_SERVICE_SECRET server-side) so
    the browser never sees that secret directly."""
    return JSONResponse(await voz_api_client.list_restaurants())


@app.get("/api/menu")
async def menu(restaurant_id: str | None = None) -> JSONResponse:
    """This restaurant's live menu, grouped by category, for the browser to render."""
    resolved_id = _resolve_restaurant_id(restaurant_id)
    items = await voz_api_client.get_menu(resolved_id)
    grouped: dict[str, list[dict]] = {}
    for it in items:
        grouped.setdefault(it["category"], []).append(it)
    return JSONResponse({"categories": grouped})


@app.post("/api/connect", response_model=ConnectResponse)
async def connect(caller_id: str | None = None, restaurant_id: str | None = None) -> ConnectResponse:
    """
    Mint a browser token for a brand-new room and dispatch Ava into it.

    `caller_id`: a stable per-browser id (see web/index.html, which persists
    one in localStorage) used as the LiveKit participant identity. Every
    call still gets its own fresh room, but reusing the same identity across
    sessions is what lets main.py's `_extract_caller_phone` -> recall/recent-
    order lookup recognize a "returning" browser tester at all -- without
    this, each session minted a brand-new random identity and every browser
    test looked like a first-time caller, no matter how many times you
    called back.

    `restaurant_id`: which tenant this simulated call is for -- falls back to
    DEFAULT_RESTAURANT_ID when omitted. Passed to the dispatched agent job as
    metadata (see main.py's entrypoint()), the same mechanism a real
    SIP/Twilio dispatch would use to tell the agent which restaurant a call
    belongs to.
    """
    if not (LIVEKIT_URL and LIVEKIT_API_KEY and LIVEKIT_API_SECRET):
        raise HTTPException(
            status_code=500,
            detail="LIVEKIT_URL / LIVEKIT_API_KEY / LIVEKIT_API_SECRET are not "
            "set in .env — needed for the browser client.",
        )
    resolved_id = _resolve_restaurant_id(restaurant_id)

    suffix = secrets.token_hex(3)
    room_name = f"web-call-{suffix}"
    identity = caller_id or f"web-caller-{suffix}"

    # 1) Dispatch the agent into the room (agent_name means it won't auto-join).
    lkapi = api.LiveKitAPI(
        url=LIVEKIT_URL, api_key=LIVEKIT_API_KEY, api_secret=LIVEKIT_API_SECRET
    )
    try:
        await lkapi.agent_dispatch.create_dispatch(
            api.CreateAgentDispatchRequest(
                agent_name=AGENT_NAME,
                room=room_name,
                metadata=json.dumps({"restaurant_id": resolved_id}),
            )
        )
    except Exception as exc:  # noqa: BLE001 - surface any dispatch failure to the UI
        await lkapi.aclose()
        raise HTTPException(
            status_code=502,
            detail=f"Could not dispatch agent '{AGENT_NAME}'. Is `python main.py "
            f"dev` running? ({exc})",
        ) from exc
    await lkapi.aclose()

    # 2) Mint the browser's join token for that same room.
    token = (
        api.AccessToken(LIVEKIT_API_KEY, LIVEKIT_API_SECRET)
        .with_identity(identity)
        .with_name("Web Caller")
        .with_grants(
            api.VideoGrants(
                room_join=True,
                room=room_name,
                can_publish=True,
                can_subscribe=True,
            )
        )
        .to_jwt()
    )

    return ConnectResponse(
        url=LIVEKIT_URL, token=token, room=room_name, identity=identity
    )


@app.get("/")
def index() -> FileResponse:
    return FileResponse(os.path.join(WEB_DIR, "index.html"))


# Serve any other static assets under /web (kept minimal; index.html is
# self-contained today, but this makes it easy to add images/css later).
app.mount("/web", StaticFiles(directory=WEB_DIR), name="web")


if __name__ == "__main__":
    import threading
    import webbrowser

    import uvicorn

    port = int(os.environ.get("WEB_PORT", "8000"))
    caller_url = f"http://localhost:{port}"
    print(f"\n  Ava web client: {caller_url}")
    print(
        "  Kitchen/order board: use the real admin dashboard (vozai app) -- "
        "the local /kitchen dev page was retired along with local SQLite.\n"
    )

    # Auto-open the caller tab shortly after startup (delay gives uvicorn
    # time to bind the port).
    threading.Timer(1.0, lambda: webbrowser.open(caller_url)).start()

    uvicorn.run(app, host="0.0.0.0", port=port, log_level="info")
