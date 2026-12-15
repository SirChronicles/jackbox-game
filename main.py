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


def generate_room_code() -> str:
    return "".join(random.choices(string.ascii_uppercase + string.digits, k=4))


def build_room_update(room_code: str) -> dict:
    players = room_players.get(room_code, [])
    return {
        "type": "room_update",
        "room_code": room_code,
        "players": players,
        "player_count": len(players),
        "config": load_config().model_dump(),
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


@app.websocket("/ws/lobby/{room_code}")
async def lobby_ws(websocket: WebSocket, room_code: str):
    await websocket.accept()
    room_code = room_code.upper()
    # Reject rooms with invalid codes so the client gets a clear error message.
    if len(room_code) != 4 or not room_code.isalnum():
        await websocket.send_json({"type": "error", "detail": "Room code must be 4 letters or digits."})
        await websocket.close(code=1008, reason="Invalid room code")
        return
    room_connections.setdefault(room_code, []).append(websocket)
    room_players.setdefault(room_code, [])

    await websocket.send_json(build_room_update(room_code))

    try:
        while True:
            data = await websocket.receive_json()
            msg_type = data.get("type")
            if msg_type == "join":
                nickname = str(data.get("nickname", "Guest")).strip()[:24] or "Guest"
                avatar = str(data.get("avatar", ""))
                players = room_players[room_code]
                if not any(p.get("ws_id") == id(websocket) for p in players):
                    players.append(
                        {
                            "ws_id": id(websocket),
                            "nickname": nickname,
                            "avatar": avatar,
                            "ready": False,
                        }
                    )
                await broadcast(room_code, build_room_update(room_code))
            elif msg_type == "start_game":
                if len(room_players.get(room_code, [])) >= 2:
                    await broadcast(
                        room_code,
                        {"type": "game_started", "room_code": room_code, "config": load_config().model_dump()},
                    )
            elif msg_type == "ping":
                await websocket.send_json({"type": "pong"})
    except WebSocketDisconnect:
        pass
    finally:
        conns = room_connections.get(room_code, [])
        if websocket in conns:
            conns.remove(websocket)
        room_players[room_code] = [p for p in room_players.get(room_code, []) if p.get("ws_id") != id(websocket)]
        if not room_connections.get(room_code):
            room_connections.pop(room_code, None)
            room_players.pop(room_code, None)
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