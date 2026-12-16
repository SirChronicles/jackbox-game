from typing import List, Optional

from pydantic import BaseModel, Field


class CastCard(BaseModel):
    name: str
    voice: str
    prompt: str


class GameConfig(BaseModel):
    llm_base_url: str = "http://192.168.1.101:11434/v1"
    llm_model: str = "jetelain/Qwen3.8-27B:latest"
    tts_base_url: str = "http://192.168.1.101:8880/v1"
    cast_cards: List[CastCard] = [
        CastCard(
            name="Narrator",
            voice="bm_george",
            prompt="Straight-man game show host who introduces rounds, reads prompts, and keeps the show moving without scoring.",
        ),
        CastCard(
            name="Simon the Cynic",
            voice="bm_lewis",
            prompt="Comically mean, overly critical, never impressed, points out every tiny flaw.",
        ),
        CastCard(
            name="Professor Pretentious",
            voice="bf_emma",
            prompt="Takes everything way too seriously, over-analyzes crude drawings and silly answers as high-brow avant-garde art.",
        ),
        CastCard(
            name="Captain Chaos",
            voice="af_heart",
            prompt="Unpredictable wildcard who scores based on bizarre personal criteria, snacks, or vibes.",
        ),
    ]
    grated_mode: bool = False
    round_timer_seconds: int = 60
    drawing_timer_seconds: int = 30
    rounds_enabled: List[bool] = [True, True, True, True, True, True]
    game_started: bool = False


class LLMModelsResponse(BaseModel):
    models: List[str]


class ServiceStatus(BaseModel):
    ok: bool
    detail: str


class TestConnectionsResponse(BaseModel):
    llm: ServiceStatus
    tts: ServiceStatus


class TTSRequest(BaseModel):
    text: Optional[str] = None
    voice: str = "bm_george"
    role: Optional[str] = None


class JoinMessage(BaseModel):
    type: str = "join"
    nickname: str
    avatar: str = ""


class StartGameMessage(BaseModel):
    type: str = "start_game"