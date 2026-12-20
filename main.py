import asyncio
import base64
import io

from PIL import Image
import json
import os
import random
import string
import sys
import time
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
from llm_service import (
    RECENT_LINES_LIMIT,
    build_judging_speak_batch,
    generate_concepts,
    generate_finale,
    generate_round_scenario,
    judge_drawings,
    spare_concept,
    generate_score_commentary,
    judge_round,
    judge_brawls,
)
from schemas import GameConfig, MAX_REBUTTALS, TTSRequest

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
    owners = room_ws_owner.get(room_code, {})
    private_prompt = (message.get("type") == "game_state" and message.get("phase") == "prompt"
                      and message.get("current_round") == 4)
    for ws in list(room_connections.get(room_code, [])):
        # Phones never play the show. Keep full-resolution artwork and scores on the TV.
        if message.get("type") == "speak_batch" and ws in owners:
            continue
        try:
            # Personalize both the initial prompt and the countdown update.
            if private_prompt and ws in owners:
                await ws.send_json(build_my_state_message(room_code, owners[ws]))
            else:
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


# ---------------------------------------------------------------------------
# Game state
#
# One GameSession per room. The session survives player refreshes/reconnects:
# the active round prompt, timer, and submissions live here, and every
# reconnecting client is re-sent the current state via build_state_message().
# ---------------------------------------------------------------------------

ACTIVE_ROUND_NUMBERS = [1, 2, 3, 4, 5, 6]
DRAWING_ROUNDS = {2, 4, 6}


def round_seconds(cfg, number):
    return cfg.drawing_timer_seconds if number in DRAWING_ROUNDS else cfg.round_timer_seconds


def valid_drawing(url):
    prefix = "data:image/png;base64,"
    if not isinstance(url, str) or len(url) > 1600000 or not url.startswith(prefix):
        return False
    try:
        raw = base64.b64decode(url[len(prefix):], validate=True)
        with Image.open(io.BytesIO(raw), formats=["PNG"]) as image:
            if image.size != (512, 512) or image.is_animated:
                return False
            image.load()
        return True
    except (ValueError, OSError, SyntaxError, Image.DecompressionBombError):
        return False


LEADERBOARD_HOLD_SECONDS = 4.0
# Safety net: if the TV never reports the judging show finished (tab closed,
# TTS host down, autoplay blocked), reveal the scoreboard anyway after this.
TTS_SHOW_TIMEOUT_SECONDS = 180.0
# Safety net: if the TV never reports the narrator's setup read-aloud finished
# (tab closed, TTS host down), start the judging show anyway after this.
NARRATOR_DONE_TIMEOUT_SECONDS = 90.0
# Safety net: if the TV never reports the narrator's setup read-aloud finished,
# start the round timer anyway after this so the phones aren't held hostage.
NARRATOR_READALOUD_TIMEOUT_SECONDS = 90.0


class GameSession:
    def __init__(self, room_code: str):
        self.room_code = room_code
        self.phase = "idle"  # idle | prompt | judging | leaderboard | finished
        self.rounds: List[int] = []
        self.round_index = 0
        self.current_round = None
        self.scenario = None
        self.submissions: Dict[str, dict] = {}
        self.secret_concepts: Dict[str, str] = {}
        self.art_scores: Dict[str, list[int]] = {}
        self.timer_deadline = 0.0
        self.scores: Dict[str, int] = {}
        self.leaderboard = None
        self.timer_task: asyncio.Task | None = None
        self.finished = False
        # Judging-show TTS completion: the TV echoes tts_done when its audio
        # queue drains; _run_judging awaits this before revealing scores.
        self.show_id: str | None = None
        self.tts_done_event: asyncio.Event | None = None
        # Narrator setup read-aloud completion: the TV echoes tts_queue_empty
        # once the round's narrator_setup line has finished. _run_judging
        # awaits this before queuing the judging show so the show never starts
        # while the scenario is still on air.
        self.narrator_done_event: asyncio.Event | None = None
        # Set once the TV echoes show_received for the judging show batch.
        # Gates the show_id-agnostic tts_queue_empty fallback so a stale
        # queue-empty from the narrator setup can't unblock judging early.
        self.show_in_flight = False
        # Set once the leaderboard has been revealed (phase "judging" but the
        # scoreboard is on screen while the narrator's closing commentary
        # plays). build_state_message uses this to expose the leaderboard.
        self.leaderboard_revealed = False
        # Set once the round's narrator_setup speak message has been queued.
        # Gates narrator_done_event so a stale tts_queue_empty from the
        # previous round's show can't unblock the judging task early.
        self.narrator_setup_queued = False
        # Commentary (closing narrator line) completion: set when the TV's
        # queue drains after the commentary is queued. _run_judging awaits
        # this before advancing. commentary_in_flight gates it so a stale
        # queue-empty from the show can't unblock it early.
        self.commentary_done_event: asyncio.Event | None = None
        self.commentary_in_flight = False
        # Rolling list of the last N spoken judge critiques, handed to the LLM
        # with a strict "never repeat/paraphrase/reuse" rule so the panel stops
        # sounding like the same voice every round. Cleared on a new game.
        self.recent_judge_lines: List[str] = []
        self.recent_scenarios: List[str] = []


    def cancel_timer(self) -> None:
        if self.timer_task is not None:
            self.timer_task.cancel()
            self.timer_task = None

    def reset(self) -> None:
        self.cancel_timer()
        self.phase = "idle"
        self.rounds = []
        self.round_index = 0
        self.current_round = None
        self.scenario = None
        self.submissions = {}
        self.secret_concepts = {}
        self.art_scores = {}
        self.timer_deadline = 0.0
        self.scores = {}
        self.leaderboard = None
        self.finished = False
        # Wake any judging task blocked on the show's tts_done so it bails out
        # (it re-checks the phase and returns) instead of waiting the timeout.
        if self.tts_done_event is not None:
            self.tts_done_event.set()
        self.show_id = None
        self.tts_done_event = None
        if self.narrator_done_event is not None:
            self.narrator_done_event.set()
        self.narrator_done_event = None
        self.show_in_flight = False
        self.leaderboard_revealed = False
        self.narrator_setup_queued = False
        if self.commentary_done_event is not None:
            self.commentary_done_event.set()
        self.commentary_done_event = None
        self.commentary_in_flight = False
        self.recent_judge_lines = []
        self.recent_scenarios = []


game_sessions: Dict[str, GameSession] = {}


def get_session(room_code: str) -> GameSession:
    session = game_sessions.get(room_code)
    if session is None:
        session = game_sessions[room_code] = GameSession(room_code)
    return session


def build_state_message(room_code: str) -> dict:
    """Full game state for a (re)connecting client: phase, active round,
    timer, and the player's own submission so a mid-round refresh resumes
    exactly where it left off."""
    session = get_session(room_code)
    cfg = load_config()
    msg = {
        "type": "game_state",
        "room_code": room_code,
        "phase": session.phase,
        "rounds": session.rounds,
        "round_index": session.round_index,
        "current_round": session.current_round,
        "scenario": session.scenario,
        "round_mode": "drawing" if session.current_round in DRAWING_ROUNDS else "text",
        "submitted_ids": list(session.submissions),
        "round_timer_seconds": round_seconds(cfg, session.current_round),
        "timer_deadline": session.timer_deadline,
        "scores": session.scores,
        # Only expose the leaderboard once the judging show has finished and
        # the phase has moved on — never while the judges are still talking.
        "leaderboard": session.leaderboard if session.phase in ("leaderboard", "finished") else None,
        "grated_mode": cfg.grated_mode,
    }
    return msg


def build_my_state_message(room_code: str, player_id: str) -> dict:
    """game_state plus this player's own submission (for /play phones)."""
    msg = build_state_message(room_code)
    session = get_session(room_code)
    if session.current_round == 4 and session.phase == "prompt" and session.scenario:
        if player_id not in session.secret_concepts:
            session.secret_concepts[player_id] = spare_concept(session.secret_concepts.values())
        concept = session.secret_concepts[player_id]
        msg["secret_concept"] = concept
        msg["scenario"] = {**session.scenario, "phone_prompt": concept}
    sub = session.submissions.get(player_id)
    msg["my_submission"] = sub.get("text", True) if sub else None
    return msg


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


# ---------------------------------------------------------------------------
# Game flow: prompt -> judging -> leaderboard -> next round or finale
# ---------------------------------------------------------------------------


def _leaderboard_rows(session: GameSession) -> List[dict]:
    players = room_players.get(session.room_code, [])
    rows = [
        {
            "player_id": p.get("player_id"),
            "nickname": p.get("nickname"),
            "avatar": p.get("avatar"),
            "score": session.scores.get(p.get("player_id"), 0),
        }
        for p in players
    ]
    rows.sort(key=lambda r: r["score"], reverse=True)
    for i, row in enumerate(rows):
        row["rank"] = i + 1
    return rows


async def _round_timer(room_code: str) -> None:
    """Countdown for the active prompt phase; ends the round at 0."""
    session = get_session(room_code)
    try:
        while session.phase == "prompt":
            remaining = session.timer_deadline / 1000 - time.time()
            if remaining <= 0:
                # Do not cancel this task during the judging broadcast.
                session.timer_task = None
                await _end_prompt_phase(room_code)
                return
            await asyncio.sleep(min(1.0, max(remaining, 0.1)))
    except asyncio.CancelledError:
        return


async def _end_prompt_phase(room_code: str) -> None:
    """Timer hit 0 (or everyone submitted): move to judging."""
    session = get_session(room_code)
    if session.phase != "prompt":
        return
    session.cancel_timer()
    session.phase = "judging"
    await broadcast(room_code, build_state_message(room_code))
    spawn_background(_run_judging(room_code))


async def _run_judging(room_code: str) -> None:
    """Batch-judge the round, queue the announcer show, WAIT for the TV to
    finish speaking it (tts_done), then reveal the animated leaderboard and
    advance to the next round.

    Sequence:
      1. Wait for the narrator's setup read-aloud to finish (the show must
         never start while the scenario is still on air).
      2. Queue the judging show (intro, reveals, playouts, judges, outro).
      3. Wait for the show to finish (tts_done).
      4. Reveal the animated leaderboard.
      5. Queue the narrator's closing commentary as a standalone line and
         wait for the queue to drain — the scoreboard is on screen the whole
         time the commentary plays (scores + commentary simultaneously).
      6. Hold the leaderboard, then advance to the next round.

    If the TV is offline, the waits are skipped (the audio can't play anyway)
    so the game keeps moving for the phones.
    """
    session = get_session(room_code)
    cfg = load_config()
    players = room_players.get(room_code, [])
    entries = [
        {
            "player_id": p.get("player_id"),
            "player_name": p.get("nickname") or "Player",
            "text": session.submissions.get(p.get("player_id"), {}).get("text", ""),
        }
        for p in players
    ]
    if not entries:
        session.phase = "idle"
        await broadcast(room_code, build_state_message(room_code))
        return

    tv_online = bool(room_connections.get(room_code))

    # 1) Hold the show until the narrator has finished reading the setup.
    # A timeout is the safety net if the TV tab is closed / TTS host is down.
    if session.narrator_done_event is not None and tv_online:
        try:
            await asyncio.wait_for(
                session.narrator_done_event.wait(), timeout=NARRATOR_DONE_TIMEOUT_SECONDS
            )
        except asyncio.TimeoutError:
            pass
        except asyncio.CancelledError:
            return
    if session.phase != "judging":
        return

    if session.current_round in DRAWING_ROUNDS:
        for entry in entries:
            entry["image"] = session.submissions.get(entry["player_id"], {}).get("image")
        if session.current_round == 2:
            judgment = await judge_brawls(cfg, entries, session.scenario)
        else:
            judgment = await judge_drawings(
                cfg, session.current_round, entries, session.scenario, session.secret_concepts
            )
    else:
        judgment = await judge_round(
            cfg, session.current_round, entries, session.scenario,
            recent_judge_lines=session.recent_judge_lines,
        )
    if session.phase != "judging":
        return

    # Feed the anti-repetition memory: remember every critique the judges
    # actually spoke this round (capped at the last 20) so the next round's
    # prompt can forbid reusing them.
    for j in judgment["player_judgments"]:
        # Gemma tends to supply every comeback. Vary who gets the last word
        # before recording the lines, so memory matches what the TV plays.
        if j.get("rebuttals"):
            j["rebuttals"] = j["rebuttals"][:random.randint(1, MAX_REBUTTALS)]
        for r in j["judge_reviews"] + j.get("rebuttals", []):
            line = (r.get("spoken_critique") or "").strip()
            if line:
                session.recent_judge_lines.append(line)
    if len(session.recent_judge_lines) > RECENT_LINES_LIMIT:
        session.recent_judge_lines = session.recent_judge_lines[-RECENT_LINES_LIMIT:]

    if session.current_round == 4:
        session.art_scores = {
            j["player_id"]: [r["accuracy"] for r in j["judge_reviews"]]
            for j in judgment["player_judgments"]
        }

    # Each round has already applied its own scoring rules.
    for pid, points in judgment["round_points"].items():
        session.scores[pid] = session.scores.get(pid, 0) + points

    # Build the leaderboard now (scores are final); it is revealed in step 4.
    session.leaderboard = {
        "round": session.current_round,
        "rows": _leaderboard_rows(session),
        "round_points": judgment["round_points"],
        "censored": judgment["censored"],
    }

    # Generate the closing commentary in parallel with the show so it's ready
    # the moment the show ends (no dead air between the outro and the reveal).
    names = {p.get("player_id"): p.get("nickname") or "Player" for p in players}
    commentary_task = asyncio.create_task(
        generate_score_commentary(
            cfg, session.current_round, judgment["round_points"], session.scores, names
        )
    )

    # 2) Queue the judging show through the existing TTS pipeline. The TV
    # echoes tts_done (with this show_id) once its audio queue drains.
    show_id = f"show_{session.current_round}_{int(time.time() * 1000)}"
    session.show_in_flight = False
    session.show_id = show_id
    session.tts_done_event = asyncio.Event()
    batch = build_judging_speak_batch(cfg, judgment, entries, show_id)
    await broadcast(room_code, batch)

    # 3) Wait for the TV to finish the show (skipped when the TV is offline —
    # the audio can't play anyway, so the phones shouldn't wait for it).
    if tv_online:
        try:
            timeout = TTS_SHOW_TIMEOUT_SECONDS
            if session.current_round in (4, 6):
                # Allow a full narration and panel per drawing in larger rooms.
                timeout = max(timeout, 75 * len(judgment["player_judgments"]))
            # Only extend the safety net. Normal progression still follows the TV's drain event.
            timeout += 8 * sum(len(j["rebuttals"]) + 1 for j in judgment["player_judgments"]
                               if j.get("rebuttals"))
            await asyncio.wait_for(session.tts_done_event.wait(), timeout=timeout)
        except asyncio.TimeoutError:
            pass
        except asyncio.CancelledError:
            commentary_task.cancel()
            return

    # A reset (or any other phase change) may have happened while we waited:
    # don't reveal a leaderboard on a session that's no longer judging.
    if session.phase != "judging":
        commentary_task.cancel()
        return

    # 4) Reveal the animated leaderboard NOW — the closing commentary plays
    # over it, so the room sees the scores while the narrator talks.
    session.phase = "leaderboard"
    session.leaderboard_revealed = True
    await broadcast(room_code, build_state_message(room_code))

    # 5) Queue the commentary as a standalone line (no show_id) and wait for
    # the TV's queue to drain before advancing. Skipped when the TV is offline.
    narrator = cfg.cast_cards[0] if cfg.cast_cards else None
    try:
        commentary = await commentary_task
    except asyncio.CancelledError:
        return
    except Exception:
        commentary = ""
    if commentary and tv_online:
        session.commentary_done_event = asyncio.Event()
        session.commentary_in_flight = True
        await broadcast(
            room_code,
            {
                "type": "speak",
                "role": "narrator",
                "speaker_name": narrator.name if narrator else "Announcer",
                "voice": narrator.voice if narrator else "bm_george",
                "text": commentary,
            },
        )
        try:
            await asyncio.wait_for(
                session.commentary_done_event.wait(), timeout=TTS_SHOW_TIMEOUT_SECONDS
            )
        except asyncio.TimeoutError:
            pass
        except asyncio.CancelledError:
            return

    if session.phase != "leaderboard":
        return

    # 6) Hold the animated leaderboard, then advance to the next round.
    try:
        await asyncio.sleep(LEADERBOARD_HOLD_SECONDS)
    except asyncio.CancelledError:
        return
    await _advance_round(room_code)


async def _advance_round(room_code: str) -> None:
    session = get_session(room_code)
    if session.phase != "leaderboard":
        return
    session.round_index += 1
    if session.round_index >= len(session.rounds):
        await _finish_game(session)
        return
    await _start_round(room_code)


async def _finish_game(session: GameSession) -> None:
    session.phase = "finished"
    session.finished = True
    board = {"round": None, "rows": _leaderboard_rows(session),
             "round_points": {}, "censored": {}, "final": True}
    session.leaderboard = board
    await broadcast(session.room_code, build_state_message(session.room_code))
    ceremony = await generate_finale(load_config(), board["rows"])
    # Play Again or Reset may have happened during the model call.
    if session.leaderboard is board and ceremony["items"]:
        await broadcast(session.room_code, ceremony)


async def _play_again(room_code: str) -> None:
    session = get_session(room_code)
    if session.phase != "finished":
        return
    session.reset()
    room_players[room_code] = [p for p in room_players.get(room_code, []) if p.get("connected")]
    for player in room_players[room_code]:
        player["ready"] = False
    cfg = load_config()
    cfg.game_started = False
    save_config(cfg)
    await broadcast(room_code, {"type": "play_again"})
    await broadcast(room_code, build_room_update(room_code))
    ensure_joke_loop(room_code)


def art_reveal(session: GameSession, payload: dict) -> dict | None:
    pid = payload.get("player_id")
    if (session.current_round != 4 or session.phase != "judging" or not session.show_id
            or payload.get("show_id") != session.show_id or not isinstance(pid, str)
            or pid not in session.art_scores):
        return None
    concept = session.secret_concepts[pid]
    scores = session.art_scores[pid]
    average = sum(scores) / len(scores)
    verdict = ("Practically perfect!" if average >= 9 else "So close!" if average >= 7
               else "Partway there!" if average >= 4 else "A long way off!")
    return {"type": "art_reveal", "show_id": session.show_id, "player_id": pid,
            "concept": concept, "scores": scores,
            "text": f"The secret concept was {concept}. {verdict} Average accuracy, {average:.1f} out of ten."}


async def _start_round(room_code: str) -> None:
    session = get_session(room_code)
    cfg = load_config()
    round_number = session.rounds[session.round_index]
    session.current_round = round_number
    session.submissions = {}
    session.secret_concepts = {}
    session.art_scores = {}
    session.timer_deadline = 0
    session.leaderboard = None
    session.scenario = None
    session.phase = "prompt"

    scenario = await generate_round_scenario(
        cfg, round_number, recent_scenarios=session.recent_scenarios
    )
    concepts = {}
    if round_number == 4:
        ids = [p["player_id"] for p in room_players.get(room_code, []) if p.get("connected")]
        concepts = await generate_concepts(cfg, ids)
    if session.phase != "prompt" or session.current_round != round_number:
        return
    session.secret_concepts = concepts
    if scenario and scenario.get("narrator_setup"):
        session.recent_scenarios.append(scenario["narrator_setup"])
        if len(session.recent_scenarios) > 15:
            session.recent_scenarios = session.recent_scenarios[-15:]
    session.scenario = scenario

    # Narrator reads the setup out loud on the TV. The judging task awaits
    # narrator_done_event (set when the TV echoes tts_queue_empty) before
    # queuing the show, so the show never starts while the scenario is still
    # on air. The round timer is ALSO held until the read-aloud finishes —
    # the phones see the prompt but the countdown only starts once the
    # narrator is done talking.
    session.narrator_done_event = asyncio.Event()
    session.narrator_setup_queued = False
    narrator = cfg.cast_cards[0] if cfg.cast_cards else None
    await broadcast(
        room_code,
        {
            "type": "speak",
            "role": "narrator",
            "speaker_name": narrator.name if narrator else "Announcer",
            "voice": narrator.voice if narrator else "bm_george",
            "text": f"Round {round_number}: {scenario['round_title']}. {scenario['narrator_setup']}",
        },
    )
    session.narrator_setup_queued = True
    await broadcast(room_code, build_state_message(room_code))

    # Hold the timer until the narrator's read-aloud finishes (or the TV is
    # offline / never reports back — the timeout keeps the game moving).
    tv_online = bool(room_connections.get(room_code))
    if tv_online:
        try:
            await asyncio.wait_for(
                session.narrator_done_event.wait(),
                timeout=NARRATOR_READALOUD_TIMEOUT_SECONDS,
            )
        except asyncio.TimeoutError:
            pass
        except asyncio.CancelledError:
            return
    if session.phase != "prompt":
        return

    session.timer_deadline = int(time.time() * 1000) + round_seconds(cfg, round_number) * 1000
    await broadcast(room_code, build_state_message(room_code))
    session.timer_task = asyncio.create_task(_round_timer(room_code))


async def start_game_flow(room_code: str) -> None:
    """Kick off the round sequence for every enabled round."""
    session = get_session(room_code)
    cfg = load_config()
    enabled = cfg.rounds_enabled or []
    session.rounds = [n for n in ACTIVE_ROUND_NUMBERS if n - 1 < len(enabled) and enabled[n - 1]]
    if not session.rounds:
        await _finish_game(session)
        return
    session.round_index = 0
    session.scores = {}
    session.finished = False
    # Fresh game: the anti-repetition memory starts empty so round 1's judges
    # aren't constrained by the previous game's lines.
    session.recent_judge_lines = []
    session.recent_scenarios = []
    await _start_round(room_code)


@app.websocket("/ws/lobby/{room_code}")
async def lobby_ws(websocket: WebSocket, room_code: str):
    await websocket.accept()
    room_code = (room_code or "MAIN").upper()
    room_connections.setdefault(room_code, []).append(websocket)
    room_players.setdefault(room_code, [])
    room_ws_owner.setdefault(room_code, {})

    await websocket.send_json(build_room_update(room_code))

    # A TV that (re)loads mid-game needs the live round state to restore the
    # game screen (round panel, timer, scoreboard). Phones ignore this until
    # they join, so it's safe to send to every new connection.
    if load_config().game_started:
        await websocket.send_json(build_state_message(room_code))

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
                # If a game is in progress, hand the (re)connecting phone the
                # live round state so a mid-round refresh resumes seamlessly.
                if load_config().game_started:
                    await websocket.send_json(build_my_state_message(room_code, player_id))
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
            elif msg_type == "play_again":
                if websocket not in room_ws_owner[room_code]:
                    await _play_again(room_code)
            elif msg_type == "art_reveal":
                if websocket not in room_ws_owner[room_code]:
                    reveal = art_reveal(get_session(room_code), data)
                    if reveal:
                        await websocket.send_json(reveal)
            elif msg_type == "reset":
                # Host-side: wipe all players and game state for a fresh round.
                room_players[room_code] = []
                get_session(room_code).reset()
                # Tell EVERY connection (TV included — it never joins as a
                # player) to clear its round/leaderboard panels and audio queue.
                for w in list(room_connections[room_code]):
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
                if len(active_players) >= 2 and not load_config().game_started:
                    cfg = load_config()
                    cfg.game_started = True
                    save_config(cfg)
                    stop_joke_loop(room_code)
                    await broadcast(room_code, build_room_update(room_code))
                    await broadcast(
                        room_code,
                        {"type": "game_started", "room_code": room_code, "config": load_config().model_dump()},
                    )
                    # Kick off the round sequence in the background:
                    # the first LLM scenario call can take a while and must not
                    # block this socket's receive loop.
                    spawn_background(start_game_flow(room_code))
            elif msg_type in ("submit", "submit_drawing"):
                payload = data.get("data", data)
                player_id = room_ws_owner.get(room_code, {}).get(websocket)
                session = get_session(room_code)
                drawing = session.current_round in DRAWING_ROUNDS
                if drawing != (msg_type == "submit_drawing") or not isinstance(payload, dict):
                    continue
                if player_id and session.phase == "prompt" and session.scenario and player_id not in session.submissions:
                    key = "image" if drawing else "text"
                    value = payload.get(key) if drawing else str(payload.get(key, "")).strip()[:500]
                    if value and (not drawing or valid_drawing(value)):
                        session.submissions[player_id] = {
                            key: value,
                            "submitted_at": time.time(),
                        }
                        await websocket.send_json(
                            {"type": "submission_received", "player_id": player_id}
                        )
                        # Everyone in (and connected to) the room submitted:
                        # end the round early and go straight to judging.
                        connected = [
                            p.get("player_id")
                            for p in room_players.get(room_code, [])
                            if p.get("connected")
                        ]
                        if connected and all(pid in session.submissions for pid in connected):
                            await _end_prompt_phase(room_code)
            elif msg_type == "ping":
                await websocket.send_json({"type": "pong"})
            elif msg_type == "tts_done":
                # TV reports its audio queue has drained for a given show.
                # Signal the judging task so it can reveal the leaderboard and
                # advance — but only if this is the show it's waiting on.
                payload = data.get("data", data)
                show_id = str(payload.get("show_id", ""))
                session = get_session(room_code)
                if (
                    session.tts_done_event is not None
                    and session.show_id
                    and show_id == session.show_id
                    and not session.tts_done_event.is_set()
                ):
                    session.tts_done_event.set()
            elif msg_type == "show_received":
                # TV echo: it has actually received and queued the judging
                # show batch. Only from this moment on is a show_id-agnostic
                # tts_queue_empty allowed to unblock the judging task — a
                # stale tts_queue_empty from the round's narrator_setup
                # read-aloud (which arrives before the show is even queued)
                # must never reveal the leaderboard early.
                payload = data.get("data", data)
                show_id = str(payload.get("show_id", ""))
                session = get_session(room_code)
                if session.show_id and show_id == session.show_id:
                    session.show_in_flight = True
            elif msg_type == "tts_queue_empty":
                # TV reports its ENTIRE audio queue is now empty, along with
                # the game phase it's currently in. Three uses:
                # 1) narrator_done_event: the round's narrator_setup
                #    read-aloud has finished (it has no show_id). _run_judging
                #    awaits this before queuing the show so the show never
                #    starts while the scenario is still on air. Gated on
                #    narrator_setup_queued (a stale queue-empty from the
                #    previous round's show arrives before this round starts)
                #    and on the client's phase (prompt/judging).
                # 2) tts_done_event fallback: only honored once the TV has
                #    confirmed it received the show batch (show_in_flight).
                # 3) commentary_done_event: the closing commentary (queued
                #    after the leaderboard reveal) has finished. Gated on
                #    commentary_in_flight AND phase=="leaderboard" — the
                #    stale queue-empty from the show drain arrives while the
                #    client is still in "judging" and must not unblock it.
                payload = data.get("data", data)
                client_phase = str(payload.get("phase", ""))
                session = get_session(room_code)
                if (
                    session.narrator_setup_queued
                    and client_phase in ("prompt", "judging")
                    and session.narrator_done_event is not None
                    and not session.narrator_done_event.is_set()
                ):
                    session.narrator_done_event.set()
                if (
                    session.tts_done_event is not None
                    and session.show_in_flight
                    and not session.tts_done_event.is_set()
                ):
                    session.tts_done_event.set()
                if (
                    session.commentary_done_event is not None
                    and session.commentary_in_flight
                    and client_phase == "leaderboard"
                    and not session.commentary_done_event.is_set()
                ):
                    session.commentary_done_event.set()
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
            # A leaver may have been the last unsubmitted player: if everyone
            # still connected has submitted, end the round early.
            session = get_session(room_code)
            if session.phase == "prompt":
                connected = [
                    p.get("player_id")
                    for p in room_players.get(room_code, [])
                    if p.get("connected")
                ]
                if connected and all(pid in session.submissions for pid in connected):
                    await _end_prompt_phase(room_code)
        still_seated = bool(room_players.get(room_code))
        if not conns and not still_seated:
            room_connections.pop(room_code, None)
            room_players.pop(room_code, None)
            room_ws_owner.pop(room_code, None)
            stop_joke_loop(room_code)
            get_session(room_code).reset()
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