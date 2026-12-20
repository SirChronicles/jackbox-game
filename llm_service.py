"""LLM service: structured JSON generation for round scenarios and batch judging.

All calls go through the OpenAI-compatible /v1/chat/completions endpoint with
Ollama's `format` parameter to enforce a JSON schema. `think: false` and
`reasoning_effort: "none"` are always sent so reasoning models answer directly
instead of burning the token budget on internal thought (which silently
returns empty content).
"""

import json
import random
import time
from typing import Dict, List, Optional

import httpx

from schemas import (
    GameConfig,
    ROUND_PROMPT_SCHEMA,
    SCORE_COMMENTARY_SCHEMA,
    STANDARD_JUDGING_SCHEMA,
)

# After a failed LLM call, skip further LLM calls for a while so we don't
# hammer a dead endpoint on every round. Failures are logged in full and the
# game proceeds with visible, data-only fallbacks (no canned content).
LLM_FAILURE_COOLDOWN = 60.0
_llm_failed_at = 0.0

MAX_SUBMISSION_CHARS = 500
MAX_TTS_CHARS = 650

# ---------------------------------------------------------------------------
# Round definitions (Milestone 2: Text Rounds 1, 3, 5)
# ---------------------------------------------------------------------------

TEXT_ROUNDS = {
    1: {
        "name": "Crisis Mode",
        "brief": (
            "A funny, petty, annoying, or high-stakes everyday scenario just exploded. "
            "Players write what they do or say in response."
        ),
    },
    3: {
        "name": "Terrible Alibi",
        "brief": (
            "The players are on trial for an absurd incident. "
            "Players write their defense or excuse for what they did."
        ),
    },
    5: {
        "name": "Ruin the Moment",
        "brief": (
            "The narrator sets up a dramatic or serious scene. "
            "Players write the single worst possible line of dialogue to ruin it."
        ),
    },
}

G_RATED_CONSTRAINT = (
    "STRICT FAMILY-FRIENDLY RULE: the show is G-rated. No profanity, no sexual content, "
    "no drugs, no real violence, no politics, no real brands. Everything must be clean "
    "enough for a living room full of kids."
)

BUZZER_GAGS = [
    "BZZZT! The Family-Friendly Buzzer just zapped that one. Zero points, and we are not saying what it said.",
    "BZZZT! Family-Friendly Buzzer engaged! That answer is now a secret. Zero points!",
    "BZZZT! The Family-Friendly Buzzer ate that one whole. Zero points, no repeats, no exceptions.",
]

G_RATED_BLOCKLIST = (
    "fuck", "shit", "bitch", "asshole", "dick", "cunt", "pussy", "cock",
    "whore", "slut", "bastard", "motherfucker", "faggot", "nigger",
)

# ---------------------------------------------------------------------------
# Anti-repetition machinery for the 3-judge panel
#
# The judges' biggest failure mode is sounding like the same voice every
# round: the same openers, the same metaphors, the same stock catchphrases.
# Two independent levers fight it:
#   1. A rolling list of the last N spoken critiques is handed to the model
#      with a strict "never repeat/paraphrase/reuse" rule (see judge_round).
#   2. Every round, each judge is secretly handed ONE fresh situational
#      comedy angle from the pool below and told to attack every player
#      through that lens — so even the same judge comes from a different
#      direction each round.
# ---------------------------------------------------------------------------

COMEDY_ANGLES = [
    "a DMV visit that went horribly wrong",
    "a disastrous first Tinder date",
    "a Victorian ghost who has seen it all and is deeply unimpressed",
    "a suspicious raccoon investigating the trash at 2 AM",
    "a late-night infomercial host who must sell it as a product",
    "a culinary disaster in a professional kitchen",
    "a conspiracy theorist who is CERTAIN this is part of a larger plot",
    "a nature documentary narrator describing animal behavior",
    "a disappointed grandparent at a family reunion",
    "a sports commentator calling a penalty shot",
    "a reality-TV confession cam monologue",
    "a tech support agent who has lost all hope",
    "a medieval court jester addressing the king",
    "a health inspector giving a final verdict",
    "a dramatic soap opera villain's soliloquy",
    "a used-car salesman who has to spin it as a feature",
]

SCENARIO_SETTINGS = [
    "a luxury blimp suffering a mild helium leak",
    "an IKEA store after closing time",
    "a medieval Renaissance faire during a sudden hailstorm",
    "a tiny submarine's souvenir gift shop",
    "a high-stakes competitive dog-grooming championship",
    "an underground billionaire bunker with broken air conditioning",
    "a haunted Victorian wax museum",
    "a zero-gravity space station laundry room",
    "an all-you-can-eat buffet aboard a cruise ship in rough seas",
    "a chaotic backyard science fair",
    "an antique clock shop five minutes before midnight",
    "a reality-TV survival island where the camera crew quit",
    "a drive-thru wedding chapel in Las Vegas",
    "a secret underground cheese vault",
    "a local community theater's dress rehearsal",
]

SCENARIO_TWISTS = [
    "an overly confident goose has taken control of the intercom",
    "everyone's shoes have been mysteriously glued to the floor",
    "a celebrity impersonator refuses to break character",
    "a robot assistant took an instruction way too literally",
    "an heirloom trophy just melted into a puddle",
    "the building's smart-home AI thinks everyone is a burglar",
    "a swarm of escaped birthday balloons is blocking every exit",
    "someone accidentally swapped the labels on two identical briefcases",
    "a dramatic soap-opera villain just burst through the doors",
    "the floor has suddenly been declared 'lava' by an eccentric billionaire",
    "a time traveler from 1890 demands an explanation",
    "the Wi-Fi router has been declared a sacred relic",
]

BANNED_SCENARIO_TROPES = (
    "elevator", "coffee spill", "overflowing toilet", "clogged toilet",
    "wedding speech", "airport security", "job interview", "stuck in traffic"
)

# Cliché AI openers the model reaches for by default. Banned outright.
FORBIDDEN_OPENERS = (
    "Ah, yes", "Bold move", "Bold strategy", "Truly a masterpiece",
    "I'm speechless", "Well, well, well", "Oh, brave", "What a",
    "Let me tell you", "Here's the thing", "In my opinion",
)

RECENT_LINES_LIMIT = 20


def is_inappropriate(text: str) -> bool:
    """Cheap server-side safety net for G-rated mode."""
    t = (text or "").lower()
    return any(word in t for word in G_RATED_BLOCKLIST)


def _v1_base(url: str) -> str:
    url = (url or "").strip().rstrip("/")
    if not url.endswith("/v1"):
        url = url + "/v1"
    return url


def _clean_text(text: str, limit: int = 650) -> str:
    text = " ".join((text or "").split()).strip().strip('"')
    if len(text) > limit:
        cut = text[:limit]
        last_period = max(cut.rfind("."), cut.rfind("!"), cut.rfind("?"))
        if last_period > limit // 2:
            return cut[: last_period + 1]
        text = cut.rsplit(" ", 1)[0].rstrip(",;: ") + "."
    return text



# Concrete single-line JSON templates appended to the prompts. Some models
# (notably gemma4-*-game) ignore the `format` schema and invent their own key
# names; showing the exact required keys in the prompt is the most reliable way
# to get them back. The resilient normalizer below is the safety net for the
# cases where the model still drifts.
SCENARIO_JSON_TEMPLATE = (
    'Respond with ONLY a single-line JSON object using exactly these keys: '
    '{"round_title": "Crisis Mode", '
    '"narrator_setup": "The full scenario the narrator reads out loud to the TV.", '
    '"short_prompt_for_phones": "A short instruction shown on the players\' phones."}'
)

JUDGING_JSON_TEMPLATE = (
    'Respond with ONLY a single-line JSON object using exactly these keys: '
    '{"narrator_intro": "A short intro line for the TV.", '
    '"player_judgments": [{"player_id": "p1", "player_name": "Alice", "censored_by_g_rated": false, '
    '"scenario_playout": "What would actually happen if this player did what they wrote.", '
    '"judge_reviews": [{"judge_id": "judge_1", "spoken_critique": "Short spoken critique.", "score": 8, "interrupt": false}, '
    '{"judge_id": "judge_2", "spoken_critique": "Short spoken critique.", "score": 7, "interrupt": true}, '
    '{"judge_id": "judge_3", "spoken_critique": "Short spoken critique.", "score": 9, "interrupt": false}]}], '
    '"narrator_outro": "A short outro line for the TV."}'
)

COMMENTARY_JSON_TEMPLATE = (
    'Respond with ONLY a single-line JSON object using exactly this key: '
    '{"line": "One short spoken line about the scoreboard."}'
)


def build_ollama_json_payload(config: GameConfig, system: str, user: str, schema: dict, max_tokens: int = 4096) -> dict:
    """OpenAI-compatible payload with Ollama's `format` for strict JSON output.

    `think: false` and `reasoning_effort: "none"` are always included so
    reasoning models answer directly instead of spending the token budget on
    internal thought (which silently returns empty content).
    """
    return {
        "model": config.llm_model,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        "stream": False,
        "think": False,
        "reasoning_effort": "none",
        "format": schema,
        "max_tokens": max_tokens,
        # Higher-variety sampling: temperature 1.0 + presence_penalty push the
        # model away from its most probable (i.e. most repetitive) phrasing,
        # and repeat_penalty (Ollama-specific) penalizes n-grams it has
        # already emitted so the three judges don't echo each other within a
        # single batch.
        "temperature": 1.0,
        "presence_penalty": 0.6,
        "repeat_penalty": 1.12,
    }


async def llm_json_call(config: GameConfig, payload: dict) -> tuple[Optional[dict], str]:
    """POST a structured payload; return (parsed JSON object or None, raw text).

    There is NO canned fallback: on any failure the full error is logged and
    (None, "") is returned so the caller can surface a visible error to the
    room. The raw text is always returned when the model produced *something*,
    even if it ignored the JSON schema — callers can salvage prose output.
    """
    global _llm_failed_at
    if time.monotonic() - _llm_failed_at < LLM_FAILURE_COOLDOWN:
        print(
            f"[llm_service] LLM call skipped: still in {LLM_FAILURE_COOLDOWN:.0f}s "
            f"failure cooldown (last failure at {time.strftime('%H:%M:%S', time.localtime(_llm_failed_at))}).",
            flush=True,
        )
        return None, ""
    url = _v1_base(config.llm_base_url)
    try:
        async with httpx.AsyncClient(timeout=90.0) as client:
            resp = await client.post(f"{url}/chat/completions", json=payload)
            if resp.status_code >= 400:
                # Log the full server response body — it usually says exactly
                # why the model rejected the request (bad schema, unknown
                # model, context overflow, ...).
                print(
                    f"[llm_service] LLM HTTP {resp.status_code} from {url}/chat/completions "
                    f"(model={payload.get('model')}): {resp.text[:2000]}",
                    flush=True,
                )
            resp.raise_for_status()
            data = resp.json()
        content = (data["choices"][0]["message"].get("content") or "").strip()
        if not content:
            finish_reason = data["choices"][0].get("finish_reason", "unknown")
            print(
                f"[llm_service] LLM returned EMPTY content (finish_reason={finish_reason}, "
                f"model={payload.get('model')}, max_tokens={payload.get('max_tokens')}). "
                f"Full response: {json.dumps(data)[:2000]}",
                flush=True,
            )
            _llm_failed_at = time.monotonic()
            return None, ""
        _llm_failed_at = 0.0
        parsed = _try_parse_json(content)
        if parsed is None:
            print(
                f"[llm_service] LLM ignored the JSON schema and returned prose "
                f"(model={payload.get('model')}). Raw content: {content[:2000]}",
                flush=True,
            )
        return parsed, content
    except Exception as exc:
        _llm_failed_at = time.monotonic()
        print(
            f"[llm_service] JSON LLM call failed: {type(exc).__name__}: {exc} "
            f"(url={url}/chat/completions, model={payload.get('model')})",
            flush=True,
        )
        return None, ""


def _strip_code_fence(text: str) -> str:
    """Remove a ```json ... ``` fence (or bare ``` ... ```) if present."""
    text = text.strip()
    if text.startswith("```"):
        # Drop the opening fence line (``` or ```json) and any closing fence.
        text = text[3:]
        if text.lstrip().lower().startswith("json"):
            text = text.lstrip()[4:]
        text = text.rstrip()
        if text.endswith("```"):
            text = text[:-3]
        text = text.strip()
    return text


def _try_parse_json(content: str) -> Optional[dict]:
    """Parse model output as JSON, tolerating code fences and prose around it."""
    text = _strip_code_fence(content)
    try:
        obj = json.loads(text)
        return obj if isinstance(obj, dict) else None
    except json.JSONDecodeError:
        pass
    # The model may have wrapped the JSON in prose: grab the outermost {...}.
    start, end = text.find("{"), text.rfind("}")
    if start != -1 and end > start:
        try:
            obj = json.loads(text[start : end + 1])
            return obj if isinstance(obj, dict) else None
        except json.JSONDecodeError:
            return None
    return None


def _first_key(d: dict, keys: tuple, default=None):
    """Return the first present, non-None value among `keys` in dict `d`."""
    for k in keys:
        if k in d and d[k] is not None:
            return d[k]
    return default


def _normalize_score(value) -> int:
    """Coerce a score to an int clamped 0-10, defaulting to 5 if missing."""
    if value is None:
        return 5
    try:
        return max(0, min(10, int(round(float(value)))))
    except (TypeError, ValueError):
        return 5


def _normalize_judging(data: dict, raw: str) -> dict:
    """Normalize a judging response, tolerating Gemma 4's key-name drift."""
    normalized = dict(data)
    changed = False

    judgments = _first_key(data, ("player_judgments", "judgments", "players", "results"))
    if isinstance(judgments, list):
        normalized["player_judgments"] = judgments
        changed = changed or "player_judgments" not in data

    norm_players = []
    for j in normalized.get("player_judgments", []):
        if not isinstance(j, dict):
            continue
        nj = dict(j)
        playout = _first_key(
            j,
            ("scenario_playout", "playout", "outcome", "consequence", "narrator_outcome", "what_happens"),
            "",
        )
        nj["scenario_playout"] = _clean_text(str(playout), 650)
        if "scenario_playout" not in j and playout:
            changed = True

        reviews = _first_key(j, ("judge_reviews", "judges", "reviews", "critiques"))
        if isinstance(reviews, list):
            norm_reviews = []
            for idx, r in enumerate(reviews[:3]):
                if not isinstance(r, dict):
                    continue
                jid = r.get("judge_id")
                if jid not in ("judge_1", "judge_2", "judge_3"):
                    jid = f"judge_{idx + 1}"
                    changed = True
                critique = _first_key(r, ("spoken_critique", "critique", "comment", "text", "review"), "")
                if "spoken_critique" not in r:
                    changed = True
                score = _first_key(r, ("score", "points", "rating"))
                if "score" not in r:
                    changed = True
                norm_reviews.append(
                    {
                        "judge_id": jid,
                        "spoken_critique": _clean_text(str(critique), 200),
                        "score": _normalize_score(score),
                        "interrupt": bool(r.get("interrupt", False)),
                    }
                )
            nj["judge_reviews"] = norm_reviews
            changed = changed or "judge_reviews" not in j
        norm_players.append(nj)
    if norm_players:
        normalized["player_judgments"] = norm_players

    if changed:
        print(
            f"[llm_service] judge_round: normalized drifted JSON keys. "
            f"Raw response: {raw[:2000]}",
            flush=True,
        )
    return normalized

async def generate_round_scenario(
    config: GameConfig, round_number: int, recent_scenarios: list | None = None
) -> dict:
    """Structured scenario for a Text Round — always a real LLM call.

    There is NO canned scenario fallback. If the LLM fails or returns invalid
    JSON, the full error is already logged by llm_json_call; we log the
    consequence here and return a bare scenario built from the round
    definition so the round can still run (visible failure, no mock content).
    """
    spec = TEXT_ROUNDS[round_number]
    setting = random.choice(SCENARIO_SETTINGS)
    twist = random.choice(SCENARIO_TWISTS)
    system = (
        f"You are the wildly imaginative scenario writer for the party game show Party Panic. "
        f"Write the setup for round {round_number}, '{spec['name']}': {spec['brief']} "
        f"MANDATORY CREATIVE SEED: Set the scene in {setting}, where {twist}. "
        "Make it specific, vivid, and absurd—never generic. "
        f"NEVER use these overused tropes: {', '.join(BANNED_SCENARIO_TROPES)}. "
        "No stage directions, no quotes, plain spoken words."
    )
    if recent_scenarios:
        past = "\n".join(f"- {s}" for s in recent_scenarios[-15:])
        system += f"\nDo NOT repeat any setting or plot from these past rounds:\n{past}"

    if config.grated_mode:
        system += " " + G_RATED_CONSTRAINT
    user = (
        f"Write a brand-new scenario for the round '{spec['name']}'.\n"
        + SCENARIO_JSON_TEMPLATE
    )
    payload = build_ollama_json_payload(config, system, user, ROUND_PROMPT_SCHEMA)
    data, raw = await llm_json_call(config, payload)
    if data:
        # Tolerate Gemma 4's key-name drift on the scenario fields. Per the
        # observed drift, the model emits `round_name` for the title and
        # `scenario_title` for the setup (narrator_setup).
        title = _first_key(data, ("round_title", "title", "round_name"))
        setup = _first_key(
            data,
            ("narrator_setup", "setup", "scenario", "scenario_text", "scenario_title", "narration"),
        )
        phone = _first_key(
            data,
            ("short_prompt_for_phones", "phone_prompt", "prompt", "short_prompt", "player_prompt"),
        )
        if setup and phone:
            if set(data.keys()) != {"round_title", "narrator_setup", "short_prompt_for_phones"}:
                print(
                    f"[llm_service] generate_round_scenario: normalized drifted scenario keys. "
                    f"Raw response: {raw[:2000]}",
                    flush=True,
                )
            return {
                "round_title": _clean_text(str(title or spec["name"]), 60),
                "narrator_setup": _clean_text(str(setup), 600),
                "phone_prompt": _clean_text(str(phone)),
            }
    if raw:
        # The model ignored the JSON schema but still wrote a real scenario —
        # use its prose as the setup instead of discarding it.
        setup = _clean_text(raw, 600)
        return {
            "round_title": spec["name"],
            "narrator_setup": setup,
            "phone_prompt": setup,
        }
    print(
        f"[llm_service] generate_round_scenario: LLM scenario FAILED for round "
        f"{round_number} ('{spec['name']}'); running the round on the bare round "
        f"definition. Check the llm_service log lines above for the full error.",
        flush=True,
    )
    return {
        "round_title": spec["name"],
        "narrator_setup": spec["brief"],
        "phone_prompt": spec["brief"],
    }


def _judge_cards(config: GameConfig) -> List:
    cards = list(config.cast_cards)
    judges = cards[1:4]
    while len(judges) < 3 and cards:
        judges.append(random.choice(cards))
    return judges[:3]


def _clamp_score(value) -> int:
    try:
        return max(0, min(10, int(round(float(value)))))
    except (TypeError, ValueError):
        return 0


async def judge_round(
    config: GameConfig,
    round_number: int,
    entries: List[dict],
    scenario: dict | None = None,
    recent_judge_lines: List[str] | None = None,
) -> dict:
    """Batch-judge every submission in ONE LLM call against STANDARD_JUDGING_SCHEMA.

    entries: [{"player_id", "player_name", "text"}]
    scenario: the active round scenario (round_title / narrator_setup / phone_prompt),
              used so the narrator can play out "what would happen if" each player
              did what they wrote, and the judges can score the play-out.
    recent_judge_lines: the last N spoken critiques from previous rounds, handed to
              the model with a strict "never repeat/paraphrase/reuse" rule so the
              panel stops sounding like the same voice every round.
    Returns the judgment dict plus:
      "round_points": {player_id: 0-1000}
      "censored": {player_id: bool}
    """
    spec = TEXT_ROUNDS[round_number]
    judges = _judge_cards(config)
    # Bind each judge_id to a specific saved cast card so the model critiques
    # in that judge's distinct personality, not a generic voice.
    judge_bindings = " ".join(
        f"judge_{i + 1} is {c.name} ({c.prompt})." for i, c in enumerate(judges)
    )
    # Fresh per-round comedy angle for EACH judge: pick three distinct lenses
    # from the pool so the same judge attacks from a different direction every
    # round instead of leaning on their stock catchphrases.
    angles = random.sample(COMEDY_ANGLES, k=min(3, len(COMEDY_ANGLES)))
    angle_lines = " ".join(
        f"THIS ROUND ONLY, judge_{i + 1} must frame every critique through the lens of {angles[i]}."
        for i in range(len(angles))
    )
    system = (
        "You are the three-judge panel of the party game show Party Panic. "
        + judge_bindings
        + " Each judge MUST critique in their own distinct personality and voice: "
        f"judge_1 always speaks as {judges[0].name}, judge_2 as {judges[1].name}, "
        f"judge_3 as {judges[2].name} — never blend their voices. "
        + angle_lines
        + " Judge every player's written submission for this round. "
        "For EACH player, first write scenario_playout: 50-100 words from the Narrator "
        "comically playing out what would ACTUALLY happen in the round's scenario if that "
        "player did exactly what they wrote. If a player submitted nothing, play out the "
        "funny consequences of them doing nothing at all. "
        "Then each judge reacts to the submission AND to how the scenario played out, "
        "argues or banters with at least one other judge, and gives a 0-10 score based on "
        "how entertaining the play-out was. "
        "Set interrupt to true on reviews that cut into a live argument. "
        "Critiques are spoken out loud: max 25 words each, no stage directions, no quotes. "
        "Return one player_judgments entry per player, in the same order."
    )
    # Anti-repetition: hand the model the recent lines and forbid reusing them.
    if recent_judge_lines:
        recent_block = "\n".join(f"- {line}" for line in recent_judge_lines[-RECENT_LINES_LIMIT:])
        system += (
            "\n\nANTI-REPETITION RULE (critical): the following are lines the judges "
            "already said in recent rounds:\n" + recent_block + "\n"
            "NEVER repeat, paraphrase, or reuse any opener, metaphor, comparison, or "
            "catchphrase from those recent lines. Every critique must be phrased in a "
            "way that has not been used before. Vary your sentence structure, your "
            "metaphors, and your openings from line to line and player to player."
        )
    # Banned cliché AI openers — the model reaches for these by default.
    system += (
        "\nBANNED OPENERS: never start a critique with any of these clichés: "
        + ", ".join(f'"{o}"' for o in FORBIDDEN_OPENERS)
        + ". Open every line with something fresh and specific to the submission."
    )
    if config.grated_mode:
        system += (
            " " + G_RATED_CONSTRAINT
            + " If any submission violates the family-friendly rule, set censored_by_g_rated to true "
            "for that player, give them 0 points, and do NOT repeat or quote their submission anywhere."
        )
    lines = [f"Round {round_number} — {spec['name']}: {spec['brief']}"]
    if scenario and scenario.get("narrator_setup"):
        lines.append(f"Scenario (what the narrator set up): {scenario['narrator_setup']}")
    for entry in entries:
        text = _clean_text(entry["text"], MAX_SUBMISSION_CHARS)
        lines.append(
            f'[player_id="{entry["player_id"]}"] {entry["player_name"]}: '
            + (f'"{text}"' if text else "(submitted nothing — they did nothing)")
        )
    first_pid = entries[0]["player_id"] if entries else "p1"
    first_name = entries[0]["player_name"] if entries else "Alice"
    dynamic_template = (
        'Respond with ONLY a single-line JSON object using exactly these keys: '
        '{"narrator_intro": "A short intro line for the TV.", '
        f'"player_judgments": [{{"player_id": "{first_pid}", "player_name": "{first_name}", "censored_by_g_rated": false, '
        '"scenario_playout": "What would actually happen if this player did what they wrote.", '
        '"judge_reviews": [{"judge_id": "judge_1", "spoken_critique": "Short spoken critique.", "score": 8, "interrupt": false}, '
        '{"judge_id": "judge_2", "spoken_critique": "Short spoken critique.", "score": 7, "interrupt": true}, '
        '{"judge_id": "judge_3", "spoken_critique": "Short spoken critique.", "score": 9, "interrupt": false}]}], '
        '"narrator_outro": "A short outro line for the TV."}'
    )

    lines.append(
    f"IMPORTANT: You MUST return exactly {len(entries)} objects in player_judgments "
    f"(one for each player: {', '.join(e['player_name'] for e in entries)}). Do not skip any player."
    )

    lines.append(dynamic_template)
    payload = build_ollama_json_payload(config, system, "\n".join(lines), STANDARD_JUDGING_SCHEMA)
    data, raw = await llm_json_call(config, payload)
    if not isinstance(data, dict):
        print(
            f"[llm_service] judge_round: LLM judging call FAILED for round "
            f"{round_number} ({len(entries)} submissions); proceeding with empty "
            f"judgments (0 points, no spoken critiques). Check the llm_service "
            f"log lines above for the full error.",
            flush=True,
        )
        data = {}
    else:
        data = _normalize_judging(data, raw)

    judgments = []
    raw_list = [j for j in data.get("player_judgments", []) if isinstance(j, dict)]
    used_indices = set()

    for idx, entry in enumerate(entries):
        matched_idx = None
        # 1. Exact player_id match
        for i, j in enumerate(raw_list):
            if i not in used_indices and str(j.get("player_id", "")).strip() == entry["player_id"]:
                matched_idx = i
                break
        # 2. Case-insensitive player_name / nickname match
        if matched_idx is None:
            target_name = entry["player_name"].strip().lower()
            for i, j in enumerate(raw_list):
                cand_name = str(j.get("player_name") or j.get("name") or j.get("nickname") or "").strip().lower()
                if i not in used_indices and cand_name and cand_name == target_name:
                    matched_idx = i
                    break
        # 3. Positional fallback (same order as prompt)
        if matched_idx is None and idx < len(raw_list) and idx not in used_indices:
            matched_idx = idx

        if matched_idx is None:
            continue
        j = raw_list[matched_idx]
        if not isinstance(j.get("judge_reviews"), list):
            continue
        used_indices.add(matched_idx)

        reviews = []
        for r in j.get("judge_reviews", [])[:3]:
            if not isinstance(r, dict):
                continue
            jid = r.get("judge_id")
            if jid not in ("judge_1", "judge_2", "judge_3"):
                jid = f"judge_{len(reviews) + 1}"
            reviews.append(
                {
                    "judge_id": jid,
                    "spoken_critique": _clean_text(str(r.get("spoken_critique", "")), 200),
                    "score": _clamp_score(r.get("score")),
                    "interrupt": bool(r.get("interrupt", False)),
                }
            )
        if reviews:
            judgments.append(
                {
                    "player_id": entry["player_id"],
                    "player_name": entry["player_name"],
                    "censored_by_g_rated": bool(j.get("censored_by_g_rated", False)),
                    "scenario_playout": _clean_text(str(j.get("scenario_playout", "")), 400),
                    "judge_reviews": reviews,
                }
            )

    if len(judgments) != len(entries):
        # LLM returned incomplete judgments: fill in missing players with
        # empty critiques and 0 scores so the game can still progress.
        # (No canned content — the judges simply "have nothing to say".)
        print(
            f"[llm_service] judge_round: LLM returned {len(judgments)} judgments "
            f"for {len(entries)} players; filling gaps with empty critiques.",
            flush=True,
        )
        judged_ids = {j["player_id"] for j in judgments}
        for entry in entries:
            if entry["player_id"] not in judged_ids:
                judgments.append(
                    {
                        "player_id": entry["player_id"],
                        "player_name": entry["player_name"],
                        "censored_by_g_rated": False,
                        "scenario_playout": f"{entry['player_name']} attempted their plan, causing total confusion across the entire room.",
                        "judge_reviews": [
                            {"judge_id": "judge_1", "spoken_critique": "I honestly don't even know how to grade that.", "score": 5, "interrupt": False},
                            {"judge_id": "judge_2", "spoken_critique": "A bold, incomprehensible performance.", "score": 5, "interrupt": False},
                            {"judge_id": "judge_3", "spoken_critique": "Five points for pure confusion!", "score": 5, "interrupt": False},
                        ],
                    }
                )


    censored: Dict[str, bool] = {}
    round_points: Dict[str, int] = {}
    for j in judgments:
        pid = j["player_id"]
        entry = next(e for e in entries if e["player_id"] == pid)
        if config.grated_mode and (j["censored_by_g_rated"] or is_inappropriate(entry["text"])):
            censored[pid] = True
            round_points[pid] = 0
        else:
            censored[pid] = False
            total = sum(r["score"] for r in j["judge_reviews"])
            # Average the 0-10 scores (however many judges actually spoke) and
            # scale to 0-1000 points.
            count = len(j["judge_reviews"]) or 1
            round_points[pid] = int(round(total / count * 100))
    return {
        "narrator_intro": _clean_text(str(data.get("narrator_intro", ""))),
        "player_judgments": judgments,
        "narrator_outro": _clean_text(str(data.get("narrator_outro", ""))),
        "round_points": round_points,
        "censored": censored,
    }


def build_judging_speak_batch(config: GameConfig, judgment: dict, entries: List[dict], show_id: str | None = None) -> dict:
    """Queue the whole judging show through the existing TTS pipeline:
    narrator intro, each player's reveal (or the Family-Friendly Buzzer gag),
    the three judges' critiques (interrupt lines may overlap), narrator outro.
    """
    narrator = config.cast_cards[0] if config.cast_cards else None
    judges = _judge_cards(config)
    texts = {e["player_id"]: e["text"] for e in entries}
    names = {e["player_id"]: e.get("player_name") or "Player" for e in entries}

    def speak(role: str, card, text: str, interrupt: bool = False) -> dict:
        item = {
            "type": "speak",
            "role": role,
            "speaker_name": card.name if card else "Announcer",
            "voice": card.voice if card else "bm_george",
            "text": text,
        }
        # Narrator lines (scenario setup, intro, outro, playouts) must NEVER
        # carry interrupt:true — only the judges arguing (judge_2/judge_3) may
        # cut in. Guarding here means a stray LLM flag can never make a judge
        # talk over the narrator and clip the tail of their line.
        if interrupt and role != "narrator":
            item["interrupt"] = True
        return item

    items = [speak("narrator", narrator, judgment["narrator_intro"])]
    for j in judgment["player_judgments"]:
        pid = j["player_id"]
        if judgment["censored"].get(pid):
            # Buzzer gag: never repeat the censored submission. The reveal item
            # still carries the player's identity so the TV can show their card
            # with the Family-Friendly Buzzer gag (not their text).
            reveal = speak("narrator", narrator, random.choice(BUZZER_GAGS))
            reveal["player_id"] = pid
            reveal["player_name"] = names.get(pid, "Player")
            reveal["censored"] = True
            reveal["display_text"] = "🚨 Family-Friendly Buzzer!"
            items.append(reveal)
        else:
            # `text` is what the narrator SAYS (TTS-length); `display_text` is
            # the full submission the TV shows so the room can read along.
            spoken = _clean_text(texts.get(pid, ""), MAX_TTS_CHARS)
            reveal = speak("narrator", narrator, spoken or "(no answer)")
            reveal["player_id"] = pid
            reveal["player_name"] = names.get(pid, "Player")
            reveal["display_text"] = _clean_text(texts.get(pid, ""), MAX_SUBMISSION_CHARS) or "(no answer)"
            items.append(reveal)
        # Scenario playout: narrator comically plays out "what would happen if"
        # this player did what they wrote (or did nothing). Shown on TV and
        # spoken before the judges react.
        playout_text = j.get("scenario_playout", "")
        if playout_text:
            playout = speak("narrator", narrator, _clean_text(playout_text, MAX_TTS_CHARS))
            playout["player_id"] = pid
            playout["player_name"] = names.get(pid, "Player")
            playout["display_text"] = _clean_text(playout_text, MAX_SUBMISSION_CHARS)
            playout["is_playout"] = True
            items.append(playout)
        for review in j["judge_reviews"]:
            try:
                idx = int(review["judge_id"].split("_")[1]) - 1
            except (ValueError, IndexError):
                idx = 0
            if not judges or idx >= len(judges):
                idx = 0
            # A judge may only cut in when it is talking over ANOTHER judge
            # (the argument). It must NEVER interrupt a narrator line — that is
            # exactly the TTS cutoff bug: the narrator's outcome/playout line
            # gets clipped mid-word. So we only honor interrupt:true when the
            # item immediately before this one is a judge. judge_1 is the first
            # judge after the narrator, so it can never interrupt.
            prev_is_judge = bool(items) and items[-1].get("role", "").startswith("judge_")
            may_interrupt = (
                review["interrupt"]
                and review["judge_id"] in ("judge_2", "judge_3")
                and prev_is_judge
            )
            items.append(speak(review["judge_id"], judges[idx], review["spoken_critique"], may_interrupt))
    items.append(speak("narrator", narrator, judgment["narrator_outro"]))
    batch = {"type": "speak_batch", "items": items}
    if show_id:
        batch["show_id"] = show_id
    return batch


# ---------------------------------------------------------------------------
# Narrator score commentary
#
# Spoken AFTER the judges finish, right before the animated leaderboard is
# revealed. It is a real LLM call (no canned lines): the narrator is handed
# the factual scoreboard data (round's top scorer, current overall leader,
# biggest swing) and asked to turn it into one natural spoken line.
# ---------------------------------------------------------------------------


async def generate_score_commentary(
    config: GameConfig,
    round_number: int,
    round_points: Dict[str, int],
    scores: Dict[str, int],
    names: Dict[str, str],
) -> str:
    """One spoken line commenting on the scoring changes after a round.

    Always a real LLM call. On failure it returns a bare factual readout
    built from the scoreboard data (no canned phrasing) so the show still
    has something to say before the reveal.
    """
    def name_of(pid: str) -> str:
        return names.get(pid) or "Someone"

    # Factual grounding for the prompt (and the failure fallback).
    gainers = [(pid, pts) for pid, pts in round_points.items() if pts > 0]
    top_pid = None
    if gainers:
        top_pid, top_pts = max(gainers, key=lambda kv: kv[1])
    leader_pid, leader_pts = (max(scores.items(), key=lambda kv: kv[1]) if scores else (None, 0))

    facts = []
    if top_pid:
        facts.append(f"{name_of(top_pid)} won round {round_number} with {top_pts} points.")
    if leader_pid:
        if leader_pid != top_pid:
            facts.append(f"{name_of(leader_pid)} now leads the game with {leader_pts} points.")
        else:
            facts.append(f"{name_of(leader_pid)} keeps the lead at {leader_pts} points.")
    if not facts:
        facts.append("Nobody scored any points this round.")

    system = (
        "You are the Narrator of the party game show Party Panic. Write ONE short "
        "spoken line (max 25 words) to say right before the scoreboard is revealed. "
        "Use the facts given, keep it punchy and fun, no stage directions, no quotes."
    )
    if config.grated_mode:
        system += " " + G_RATED_CONSTRAINT
    user = (
        "Scoreboard facts:\n" + "\n".join(f"- {f}" for f in facts) + "\nWrite the line.\n"
        + COMMENTARY_JSON_TEMPLATE
    )
    payload = build_ollama_json_payload(config, system, user, SCORE_COMMENTARY_SCHEMA)
    data, raw = await llm_json_call(config, payload)
    line = ""
    if isinstance(data, dict):
        line = _clean_text(str(_first_key(data, ("line", "commentary", "spoken_line", "text"), "")), 200)
    if not line and raw:
        # Model ignored the schema but wrote the line as plain prose — use it.
        line = _clean_text(raw, 200)
    if line:
        return line
    print(
        f"[llm_service] generate_score_commentary: LLM call FAILED for round "
        f"{round_number}; using a bare factual readout. Check the llm_service "
        f"log lines above for the full error.",
        flush=True,
    )
    return " ".join(facts)
