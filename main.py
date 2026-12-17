import asyncio
import json
import os
import random
import string
import sys
from pathlib import Path
from typing import Dict, List

import httpx
from fastapi import FastAPI, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import ValidationError
from starlette.websockets import WebSocketDisconnected

from announcer import joke_message, join_roast_message, welcome_message
from schemas import GameConfig, TTSRequest

BASE_DIR = Path(__file__).resolve().parent
CONFIG_PATH = Path(os.environ.get("CONFIG_PATH", "/data/config.json"))

app = FastAPI(title="Jackbox-Style Party Game")
app.mount("/static", StaticFiles(directory=BASE_DIR / "static"), name="static")
templates = Jinja2Templates(directory=str(BASE_DIR / "templates"))


def clean_v1_base(url: str) -> str:
    url = (url or "").strip().rstrip("/")
    if not url.endswith("/v1"):
        url = url + "/v1"
    return url


def load_config() -> GameConfig:
    if CONFIG_PATH.exists():
        try:
            with open(CONFIG_PATH, "r", encoding="utf-8") as f:
                return GameConfig(**json.load(f))
        except (json.JSONDecodeError, ValueError):
            # Don't silently overwrite a corrupted config; warn so it can be fixed by hand.
            print(
                f"WARNING: {CONFIG_PATH} is corrupted; using defaults for this run (file left untouched).",
                file=sys.stderr,
            )
            return GameConfig()
    config = GameConfig()
    save_config(config)
    return config


def save_config(config: GameConfig) -> None:
    CONFIG_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(CONFIG_PATH, "w", encoding="utf-8") as f:
        json.dump(config.model_dump(), f, indent=2)


@app.on_event("startup")
def ensure_config() -> None:
    load_config()


@app.get("/", response_class=HTMLResponse)
async def index(request: Request):
    return templates.TemplateResponse(request, "index.html")


@app.get("/play", response_class=HTMLResponse)
async def play(request: Request):
    return templates.TemplateResponse(request, "play.html")


@app.get("/settings", response_class=HTMLResponse)
async def settings(request: Request):
    return templates.TemplateResponse(request, "settings.html")


@app.get("/api/config")
async def get_config():
    return JSONResponse(load_config().model_dump())


@app.post("/api/config")
async def post_config(request: Request):
    try:
        payload = await request.json()
    except Exception:
        return JSONResponse({"ok": False, "error": "Invalid JSON body."}, status_code=400)
    try:
        config = GameConfig(**payload)
    except ValidationError as exc:
        return JSONResponse({"ok": False, "error": exc.errors()[0].get("msg", "Invalid config")}, status_code=422)
    save_config(config)
    return JSONResponse({"ok": True, "config": config.model_dump()})


@app.get("/api/llm/models")
async def llm_models(base_url: str | None = None):
    config = load_config()
    url = clean_v1_base(base_url or config.llm_base_url)
    try:
        async with httpx.AsyncClient(timeout=15.0) as client:
            resp = await client.get(f"{url}/models")
            resp.raise_for_status()
            data = resp.json()
        if not isinstance(data, dict) or not data.get("data"):
            # Malformed success payload (e.g. a proxy returning an unexpected JSON shape).
            return JSONResponse({"models": [], "error": "Unexpected response from LLM server."}, status_code=502)
        return JSONResponse({"models": [m["id"] for m in data["data"] if isinstance(m, dict) and m.get("id")]})
    except Exception as exc:
        return JSONResponse({"models": [], "error": str(exc)}, status_code=502)


@app.post("/api/test-connections")
async def test_connections():
    config = load_config()
    result = {"llm": {"ok": False, "detail": ""}, "tts": {"ok": False, "detail": ""}}
    async with httpx.AsyncClient(timeout=10.0) as client:
        try:
            resp = await client.get(f"{clean_v1_base(config.llm_base_url)}/models")
            resp.raise_for_status()
            result["llm"] = {"ok": True, "detail": f"LLM reachable ({resp.status_code})"}
        except Exception as exc:
            result["llm"] = {"ok": False, "detail": f"LLM failed: {exc}"}
        try:
            resp = await client.get(f"{clean_v1_base(config.tts_base_url)}/models")
            if resp.status_code >= 400:
                resp = await client.get(f"{clean_v1_base(config.tts_base_url)}/audio/voices")
            resp.raise_for_status()
            result["tts"] = {"ok": True, "detail": f"TTS reachable ({resp.status_code})"}
        except Exception as exc:
            result["tts"] = {"ok": False, "detail": f"TTS failed: {exc}"}
    return JSONResponse(result)


async def synthesize_speech(tts_url: str, text: str, voice: str) -> Response:
    url = clean_v1_base(tts_url)
    payload = {"model": "kokoro", "input": text, "voice": voice, "response_format": "mp3"}
    async with httpx.AsyncClient(timeout=60.0) as client:
        resp = await client.post(f"{url}/audio/speech", json=payload)
        resp.raise_for_status()
        content_type = resp.headers.get("content-type", "audio/mpeg")
    return Response(content=resp.content, media_type=content_type)


@app.post("/api/tts/test")
async def tts_test(req: TTSRequest):
    config = load_config()
    return await synthesize_speech(config.tts_base_url, req.text or "Hello, this is a voice test.", req.voice)


@app.post("/api/tts/speak")
async def tts_speak(req: TTSRequest):
    config = load_config()
    return await synthesize_speech(config.tts_base_url, req.text, req.voice)


room_connections: Dict[str, List[WebSocket]] = {}
room_players: Dict[str, List[dict]] = {}
# room -> {websocket: player_id}; lets a returning player re-claim their seat
# when their phone wakes up or the browser refreshes.
room_ws_owner: Dict[str, Dict[WebSocket, str]] = {}


def generate_room_code() -> str:
    return "".join(random.choices(string.ascii_uppercase + string.digits, k=4))


def build_room_update(room_code: str) -> dict:
    players = room_players.get(room_code, [])
    config = load_config()
    return {
        "type": "room_update",
        "room_code": room_code,
        "players": players,
        "player_count": len(players),
        "grated_mode": config.grated_mode,
        "game_started": config.game_started,
        "cast": [card.model_dump() for card in config.cast_cards],
        "config": config.model_dump(),
    }


async def broadcast(room_code: str, message: dict) -> None:
    dead = []
    for ws in room_connections.get(room_code, []):
        try:
            await ws.send_json(message)
        except Exception:
            dead.append(ws)
    for ws in dead:
        if ws in room_connections.get(room_code, []):
            room_connections[room_code].remove(ws)
        try:
            await ws.close()
        except Exception:
            pass


# Background joke loops: one per active room, only run while the game is waiting.
JOKE_MIN_GAP = 25.0
JOKE_MAX_GAP = 45.0
_joke_tasks: Dict[str, asyncio.Task] = {}
_background_tasks: "set[asyncio.Task]" = set()


async def _joke_loop(room_code: str) -> None:
    try:
        while True:
            await asyncio.sleep(random.uniform(JOKE_MIN_GAP, JOKE_MAX_GAP))
            if not room_connections.get(room_code):
                return
            cfg = load_config()
            if cfg.game_started:
                return
            if not room_players.get(room_code):
                continue
            msg = await joke_message(cfg)
            await broadcast(room_code, msg)
    except asyncio.CancelledError:
        return


def ensure_joke_loop(room_code: str) -> None:
    if room_code not in _joke_tasks or _joke_tasks[room_code].done():
        _joke_tasks[room_code] = asyncio.create_task(_joke_loop(room_code))


def stop_joke_loop(room_code: str) -> None:
    task = _joke_tasks.pop(room_code, None)
    if task is not None:
        task.cancel()


def spawn_background(coro) -> asyncio.Task:
    """Fire-and-forget a coroutine while keeping a strong reference so the
    event loop doesn't garbage-collect the task mid-flight."""
    task = asyncio.create_task(coro)
    _background_tasks.add(task)
    task.add_done_callback(_background_tasks.discard)
    return task


async def _broadcast_soon(room_code: str, make_message) -> None:
    """Build and send a slow (LLM-backed) message without blocking a handler's
    receive loop. The caller's socket may already be gone by the time the
    message is ready; that's fine, the player will hear it after reconnecting
    if still in the room, or simply miss a one-off line.
    """
    try:
        msg = await make_message()
        if msg is not None:
            await broadcast(room_code, msg)
    except asyncio.CancelledError:
        raise
    except Exception:
        pass


@app.websocket("/ws/lobby/{room_code}")
async def lobby_ws(websocket: WebSocket, room_code: str):
    await websocket.accept()
    room_code = (room_code or "MAIN").upper()
    room_connections.setdefault(room_code, []).append(websocket)
    room_players.setdefault(room_code, [])
    room_ws_owner.setdefault(room_code, {})

    await websocket.send_json(build_room_update(room_code))

    # First viewer of the room gets the announcer's opening line.
    if len(room_connections[room_code]) == 1 and not room_players.get(room_code):
        cfg = load_config()
        if not cfg.game_started:
            await broadcast(room_code, welcome_message(cfg))
            ensure_joke_loop(room_code)

    try:
        while True:
            data = await websocket.receive_json()
            msg_type = data.get("type")
            if msg_type == "join":
                payload = data.get("data", data)
                player_id = str(payload.get("player_id", "")).strip()[:64]
                nickname = str(payload.get("nickname", "Guest")).strip()[:24] or "Guest"
                avatar = str(payload.get("avatar", ""))
                players = room_players[room_code]
                existing = next((p for p in players if p.get("player_id") == player_id), None) if player_id else None
                is_new = existing is None
                if is_new:
                    player_id = player_id or "p_" + "".join(random.choices(string.ascii_lowercase + string.digits, k=16))
                    players.append(
                        {
                            "player_id": player_id,
                            "nickname": nickname,
                            "avatar": avatar,
                            "ready": False,
                            "connected": True,
                        }
                    )
                else:
                    # Returning player (phone woke, browser refreshed): re-claim the seat.
                    existing["nickname"] = nickname
                    existing["avatar"] = avatar
                    existing["connected"] = True
                    # Steal the ws back from a zombie connection that never cleaned up.
                    # Drop its owner entry first so its deferred finally() can't
                    # re-mark the seat as disconnected after we just set it True.
                    stale = [w for w, pid in room_ws_owner[room_code].items() if pid == player_id and w is not websocket]
                    for w in stale:
                        room_ws_owner[room_code].pop(w, None)
                        try:
                            await w.close(code=4000)
                        except Exception:
                            pass
                room_ws_owner[room_code][websocket] = player_id
                await broadcast(room_code, build_room_update(room_code))
                if is_new:
                    cfg = load_config()
                    if not cfg.game_started:
                        # Generate the LLM roast off the receive loop: it can take
                        # tens of seconds, and blocking here would defer disconnect
                        # handling for this socket until it finishes.
                        spawn_background(
                            _broadcast_soon(
                                room_code,
                                lambda nick=nickname, av=avatar: join_roast_message(cfg, nick, av),
                            )
                        )
                    ensure_joke_loop(room_code)
            elif msg_type == "leave":
                player_id = room_ws_owner.get(room_code, {}).get(websocket)
                if player_id:
                    for p in room_players.get(room_code, []):
                        if p.get("player_id") == player_id:
                            p["connected"] = False
                await broadcast(room_code, build_room_update(room_code))
            elif msg_type == "kick":
                # Host-side: permanently remove a stuck player from the lobby.
                payload = data.get("data", data)
                player_id = str(payload.get("player_id", "")).strip()[:64]
                players = room_players[room_code]
                victim = next((p for p in players if p.get("player_id") == player_id), None)
                if victim is not None:
                    room_players[room_code] = [p for p in players if p.get("player_id") != player_id]
                    await broadcast(room_code, build_room_update(room_code))
                    # Tell the kicked client (if its socket is still alive) to reset itself.
                    for w, pid in list(room_ws_owner[room_code].items()):
                        if pid == player_id:
                            try:
                                await w.send_json({"type": "kicked", "player_id": player_id})
                            except Exception:
                                pass
            elif msg_type == "reset":
                # Host-side: wipe all players and game state for a fresh round.
                room_players[room_code] = []
                for w in list(room_ws_owner[room_code]):
                    try:
                        await w.send_json({"type": "lobby_reset"})
                    except Exception:
                        pass
                stop_joke_loop(room_code)
                cfg = load_config()
                if cfg.game_started:
                    cfg.game_started = False
                    save_config(cfg)
                await broadcast(room_code, build_room_update(room_code))
                cfg = load_config()
                await broadcast(room_code, welcome_message(cfg))
                ensure_joke_loop(room_code)
            elif msg_type == "set_grated":
                payload = data.get("data", data)
                cfg = load_config()
                cfg.grated_mode = bool(payload.get("grated_mode", cfg.grated_mode))
                save_config(cfg)
                await broadcast(room_code, build_room_update(room_code))
            elif msg_type == "start_game":
                active_players = [p for p in room_players.get(room_code, []) if p.get("connected")]
                if len(active_players) >= 2:
                    cfg = load_config()
                    cfg.game_started = True
                    save_config(cfg)
                    stop_joke_loop(room_code)
                    await broadcast(room_code, build_room_update(room_code))
                    await broadcast(
                        room_code,
                        {"type": "game_started", "room_code": room_code, "config": load_config().model_dump()},
                    )
            elif msg_type == "ping":
                await websocket.send_json({"type": "pong"})
    except (WebSocketDisconnect, WebSocketDisconnected):
        # WebSocketDisconnect: the client closed. WebSocketDisconnected: the
        # socket was closed underneath us (e.g. a stale duplicate connection was
        # closed by a re-join, or the room cleaned up while we were awaiting).
        # Either way the finally block below runs the same cleanup.
        pass
    finally:
        conns = room_connections.get(room_code, [])
        if websocket in conns:
            conns.remove(websocket)
        owner = room_ws_owner.get(room_code, {})
        player_id = owner.pop(websocket, None)
        # Soft disconnect: keep the seat (portrait, name, score) alive so the
        # player can re-claim it. The seat is removed by an explicit kick or reset.
        if player_id:
            for p in room_players.get(room_code, []):
                if p.get("player_id") == player_id:
                    p["connected"] = False
                    break
        still_seated = bool(room_players.get(room_code))
        if not conns and not still_seated:
            room_connections.pop(room_code, None)
            room_players.pop(room_code, None)
            room_ws_owner.pop(room_code, None)
            stop_joke_loop(room_code)
            # Nobody left in the room: reset the game so the host can start a new one.
            cfg = load_config()
            if cfg.game_started:
                cfg.game_started = False
                save_config(cfg)
        else:
            await broadcast(room_code, build_room_update(room_code))


@app.get("/api/room/{room_code}")
async def room_info(room_code: str):
    room_code = room_code.upper()
    return JSONResponse(
        {
            "room_code": room_code,
            "players": room_players.get(room_code, []),
            "connected": room_code in room_connections,
        }
    )


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("main:app", host="0.0.0.0", port=8000)