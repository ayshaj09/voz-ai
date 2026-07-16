"""
web_server.py

A tiny local web app so you can *talk to Ava from the browser* instead of the
terminal `console` mode.

It does three things:
  1. Serves web/index.html (the LiveKit voice client).
  2. GET  /api/menu     -> the live menu straight out of the SQLite backend.
  3. POST /api/connect  -> mints a short-lived LiveKit access token for the
                           browser AND dispatches the restaurant-ordering agent
                           into a fresh room, so the moment the browser joins,
                           Ava is already there.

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

import os
import secrets

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from livekit import api

import backend_services as db

load_dotenv()

# Must match WorkerOptions(agent_name=...) in main.py, or the dispatch below
# will target an agent name no worker is listening for.
AGENT_NAME = os.environ.get("AGENT_NAME", "restaurant-ordering-agent")

LIVEKIT_URL = os.environ.get("LIVEKIT_URL", "")
LIVEKIT_API_KEY = os.environ.get("LIVEKIT_API_KEY", "")
LIVEKIT_API_SECRET = os.environ.get("LIVEKIT_API_SECRET", "")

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

# Make sure the DB (and its seeded menu) exists even if the agent worker
# hasn't booted yet, so /api/menu works standalone.
db.init_db()


class ConnectResponse(BaseModel):
    url: str
    token: str
    room: str
    identity: str


@app.get("/api/menu")
def menu() -> JSONResponse:
    """The real menu, grouped by category, for the browser to render."""
    items = db.get_menu()
    grouped: dict[str, list[dict]] = {}
    for it in items:
        grouped.setdefault(it["category"], []).append(it)
    # Preserve a sensible category order.
    order = ["Pizza", "Sides", "Drinks", "Desserts"]
    ordered = {c: grouped[c] for c in order if c in grouped}
    for c, v in grouped.items():
        ordered.setdefault(c, v)
    return JSONResponse({"categories": ordered})


@app.post("/api/connect", response_model=ConnectResponse)
async def connect(caller_id: str | None = None) -> ConnectResponse:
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
    """
    if not (LIVEKIT_URL and LIVEKIT_API_KEY and LIVEKIT_API_SECRET):
        raise HTTPException(
            status_code=500,
            detail="LIVEKIT_URL / LIVEKIT_API_KEY / LIVEKIT_API_SECRET are not "
            "set in .env — needed for the browser client.",
        )

    suffix = secrets.token_hex(3)
    room_name = f"web-call-{suffix}"
    identity = caller_id or f"web-caller-{suffix}"

    # 1) Dispatch the agent into the room (agent_name means it won't auto-join).
    lkapi = api.LiveKitAPI(
        url=LIVEKIT_URL, api_key=LIVEKIT_API_KEY, api_secret=LIVEKIT_API_SECRET
    )
    try:
        await lkapi.agent_dispatch.create_dispatch(
            api.CreateAgentDispatchRequest(agent_name=AGENT_NAME, room=room_name)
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


class StatusUpdateRequest(BaseModel):
    status: str


@app.get("/api/kitchen/orders")
def kitchen_orders() -> JSONResponse:
    """All recent orders (any status), most recent first, for the kitchen display."""
    return JSONResponse({"orders": db.get_active_orders(), "statuses": db.ORDER_STATUSES})


@app.post("/api/kitchen/orders/{order_id}/status")
def kitchen_update_status(order_id: int, body: StatusUpdateRequest) -> JSONResponse:
    """Kitchen staff mark an order accepted / in_progress / shipped."""
    updated = db.update_order_status(order_id, body.status)
    if updated is None:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid order id {order_id} or status {body.status!r} "
            f"(must be one of {db.ORDER_STATUSES}).",
        )
    return JSONResponse(updated)


@app.get("/")
def index() -> FileResponse:
    return FileResponse(os.path.join(WEB_DIR, "index.html"))


@app.get("/kitchen")
def kitchen_page() -> FileResponse:
    return FileResponse(os.path.join(WEB_DIR, "kitchen.html"))


# Serve any other static assets under /web (kept minimal; index.html is
# self-contained today, but this makes it easy to add images/css later).
app.mount("/web", StaticFiles(directory=WEB_DIR), name="web")


if __name__ == "__main__":
    import threading
    import webbrowser

    import uvicorn

    port = int(os.environ.get("WEB_PORT", "8000"))
    caller_url = f"http://localhost:{port}"
    kitchen_url = f"http://localhost:{port}/kitchen"
    print(f"\n  Ava web client:      {caller_url}")
    print(f"  Kitchen order board: {kitchen_url}\n")

    # Auto-open both tabs shortly after startup (delay gives uvicorn time to
    # bind the port) so `python web_server.py` visibly brings up the kitchen
    # screen too, instead of only the caller page.
    threading.Timer(1.0, lambda: (webbrowser.open(caller_url), webbrowser.open(kitchen_url))).start()

    uvicorn.run(app, host="0.0.0.0", port=port, log_level="info")
