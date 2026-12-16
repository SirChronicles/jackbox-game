"""Lobby announcer: LLM-generated welcome roasts and idle jokes with canned fallbacks.

The game uses an OpenAI-compatible LLM (configured in GameConfig) to write the
lines. If the LLM is unreachable or rejects a request, canned lines keep the
show going.
"""

import random
import time
from typing import Optional

import httpx

from schemas import GameConfig

MAX_SPEECH_CHARS = 300
# After a failed LLM call, go straight to canned lines for a while so we
# don't hammer a dead endpoint on every join/joke tick.
LLM_FAILURE_COOLDOWN = 60.0
_llm_failed_at = 0.0

ROLE_BY_INDEX = ["narrator", "judge_1", "judge_2", "judge_3"]

ANNOUNCER_SYSTEM = (
    "You are the voice of the live party game show 'Party Panic'. "
    "Lines are spoken out loud to players hanging out in the lobby. "
    "Keep them short, punchy and clean enough for a living room. "
    "No stage directions, no quotes, no asterisks, plain words only."
)

CANNED_NAME_ROASTS = [
    "So it's {name} we have. I've seen braver names and sadder ones.",
    "{name}, huh. Bold choice. We'll circle back on that.",
    "Welcome, {name}. Try not to disappoint us before round one.",
    "{name} just walked in. The rest of you have been warned.",
]

CANNED_ART_SWIPES = [
    "And that profile picture... looks like a crime scene under investigation.",
    "Their portrait? A seismograph of a very shaky hand.",
    "The drawing is... a brave interpretation of 'I was holding the pen sideways'.",
    "That portrait has more ambition than the artist, and the artist is scared.",
]

CANNED_JOKES = [
    "Why don't atoms ever hang out together? Because they don't have the mass.",
    "I told my friend his portrait had real character. He asked which one. All of them.",
    "My roommate's alarm clock has nine snooze settings. He uses all nine.",
    "I'm reading a book about anti-gravity. It's impossible to put down.",
    "There are two hard things in life: taxes, and not laughing when the judges roast you.",
    "I used to hate faceless cartoon characters. Then I met some of them in person.",
    "Parallel lines have so much in common. Shame I'll never introduce them.",
    "Why did the scarecrow win an award? He was outstanding in his field.",
    "I told a joke once. It's still waiting for a punchline.",
    "What do you call a fake noodle? An impasta.",
    "This lobby has great acoustics. I can hear the silence from everywhere.",
    "I'd tell you a chemistry joke, but I know I wouldn't get a reaction.",
]


def _v1_base(url: str) -> str:
    url = (url or "").strip().rstrip("/")
    if not url.endswith("/v1"):
        url = url + "/v1"
    return url


def _clean_line(text: str) -> str:
    text = (text or "").strip().strip('"').strip()
    text = " ".join(text.split())
    if len(text) > MAX_SPEECH_CHARS:
        text = text[:MAX_SPEECH_CHARS].rsplit(" ", 1)[0].rstrip(",;: ") + "…"
    return text


def _speak_message(card, role: str, text: str) -> dict:
    return {
        "type": "speak",
        "role": role,
        "speaker_name": card.name if card else "Announcer",
        "voice": card.voice if card else "bm_george",
        "text": text,
    }


async def llm_chat(config: GameConfig, system: str, user: str, image_data_url: Optional[str] = None) -> Optional[str]:
    """Single-shot chat completion. Returns cleaned text or None on failure."""
    global _llm_failed_at
    if time.monotonic() - _llm_failed_at < LLM_FAILURE_COOLDOWN:
        return None
    url = _v1_base(config.llm_base_url)
    content = user
    if image_data_url:
        content = [
            {"type": "text", "text": user},
            {"type": "image_url", "image_url": {"url": image_data_url}},
        ]
    payload = {
        "model": config.llm_model,
        "temperature": 1.0,
        # Reasoning models can burn 1500+ tokens on internal thought before
        # answering; a small budget silently truncated their replies to empty
        # or half-finished strings. Generous so a full roast always lands.
        "max_tokens": 4096,
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": content}],
    }
    try:
        async with httpx.AsyncClient(timeout=90.0) as client:
            resp = await client.post(f"{url}/chat/completions", json=payload)
            if resp.status_code >= 400 and image_data_url:
                # Model likely lacks vision support; retry text-only.
                payload["messages"][1]["content"] = user
                resp = await client.post(f"{url}/chat/completions", json=payload)
            resp.raise_for_status()
            data = resp.json()
        text = (data["choices"][0]["message"].get("content") or "").strip()
        if not text:
            # Empty completion (e.g. token budget spent on reasoning): don't
            # hammer the model again; use canned lines until the cooldown lapses.
            _llm_failed_at = time.monotonic()
            return None
        _llm_failed_at = 0.0
        return _clean_line(text)
    except Exception as exc:
        _llm_failed_at = time.monotonic()
        print(f"[announcer] LLM call failed: {type(exc).__name__}: {exc}", flush=True)
        return None


def welcome_message(config: GameConfig) -> dict:
    """The announcer's opening line when a room comes to life."""
    narrator = config.cast_cards[0] if config.cast_cards else None
    return _speak_message(narrator, "narrator", "Welcome to Party Panic!")


def _canned_roast(nickname: str, had_image: bool) -> str:
    line = random.choice(CANNED_NAME_ROASTS).format(name=nickname)
    if had_image:
        line += " " + random.choice(CANNED_ART_SWIPES)
    return line


async def join_roast_message(config: GameConfig, nickname: str, avatar: str) -> dict:
    """A judge roasts a new player's name and, if they sent a drawing, the art too."""
    judges = config.cast_cards[1:] or list(config.cast_cards)
    card = random.choice(judges)
    role = ROLE_BY_INDEX[config.cast_cards.index(card)] if card in config.cast_cards else "judge_1"
    image = avatar if avatar and avatar.startswith("data:image") else None

    system = (
        f"You are {card.name}, a judge on the party game Party Panic. {card.prompt} "
        "A new player just joined the lobby. Roast them: take a mean but fun swipe at their "
        "nickname, and if a profile picture they hand-drew is attached, critique the artwork too. "
        "Under 30 words, spoken style, one or two sentences, no stage directions, no quotes."
    )
    user = f'A player just joined with the nickname "{nickname}". Roast it'
    user += " — and roast their hand-drawn profile picture attached here" if image else ""
    user += ". Be specific, not mean-spirited."

    text = await llm_chat(config, system, user, image)
    if not text:
        text = _canned_roast(nickname, bool(image))
    return _speak_message(card, role, text)


async def joke_message(config: GameConfig) -> dict:
    """A random cast member cracks a short joke while players wait."""
    cards = config.cast_cards
    if not cards:
        return {"type": "speak", "role": "narrator", "speaker_name": "Announcer", "voice": "bm_george", "text": random.choice(CANNED_JOKES)}
    card = random.choice(cards)
    role = ROLE_BY_INDEX[cards.index(card)]

    system = (
        f"You are {card.name}, a judge on the party game Party Panic. {card.prompt} "
        "Players are waiting in the lobby for the game to start. Crack one very short, clean joke. "
        "Under 20 words, one or two sentences, no stage directions, no quotes."
    )
    text = await llm_chat(config, system, "Tell one short joke.")
    if not text:
        text = random.choice(CANNED_JOKES)
    return _speak_message(card, role, text)
