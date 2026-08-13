"""AI Coach API — разговорный тренажёр английского. Только backend.

Один файл, никакого фронтенда. Клиент — любой: браузер, мобильное
приложение, что угодно, что умеет WebSocket.

    python main.py                      # запуск
    uvicorn main:app --reload           # то же с автоперезагрузкой

===============================================================================
ПРОТОКОЛ
===============================================================================

REST
    GET  /api/health                 живость + что настроено
    GET  /api/personas               характеры коуча
    GET  /api/models                 доступные LLM (те, для которых есть ключ)
    POST /api/session                начать разговор -> session_id
    POST /api/session/{id}/end       завершить
    POST /api/turn/{id}              REST-ход: загрузить файл (webm/ogg/mp3/wav)
    GET  /api/stats/{user_id}        сводка по ошибкам
    GET  /api/mistakes/{user_id}     полный список ошибок
    POST /api/realtime/token         эфемерный ключ OpenAI Realtime

WebSocket  /ws/{session_id}   — основной, реалтаймовый

    Клиент шлёт СЫРОЙ PCM: signed 16-bit little-endian, 16000 Гц, моно.
    Не webm и не ogg. Причина: чанки MediaRecorder нельзя декодировать
    по отдельности (заголовки только в первом), а на PCM серверный VAD
    считается тривиально и перекодирование в горячем пути не нужно.

    В браузере это AudioWorklet: getUserMedia -> resample 16k -> Int16Array.

    Клиент -> сервер (JSON):
        {"type": "audio",  "data": "<base64 PCM16>"}   поток, чанки 20-200 мс
        {"type": "commit"}                             досрочно оборвать реплику
        {"type": "text",   "text": "..."}              ход текстом, без звука
        {"type": "cancel"}                             сбросить накопленное

    Сервер -> клиент (JSON):
        {"type": "ready",          "greeting_audio": "<base64 mp3>", ...}
        {"type": "speech_started"}                     VAD услышал голос
        {"type": "speech_ended",   "ms": 2140}         VAD услышал тишину
        {"type": "processing",     "stage": "..."}     transcribing | analysing | replying
        {"type": "pronunciation",  "overall": 82, "words": [...], ...}
        {"type": "corrections",    "items": [...]}
        {"type": "reply",          "text": "...", "audio": "<base64 mp3>"}
        {"type": "error",          "message": "..."}

    Транскрипт клиенту НЕ отправляется: он нужен модели, а не пользователю.
    Нужен для отладки — включи DEBUG_SEND_TRANSCRIPT=true в .env.

===============================================================================
"""

from __future__ import annotations

import asyncio
import base64
import binascii
import datetime as dt
import functools
import json
import logging
import os
import shutil
import struct
import time
import uuid
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import Any

import httpx
from fastapi import FastAPI, File, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict
from sqlalchemy import (
    JSON,
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    String,
    Text,
    UniqueConstraint,
    select,
)
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship

log = logging.getLogger("aicoach")


# =============================================================================
# КОНФИГУРАЦИЯ
# =============================================================================


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env", env_file_encoding="utf-8", extra="ignore"
    )

    openai_api_key: str = ""
    gemini_api_key: str = ""
    anthropic_api_key: str = ""

    default_model: str = "openai:gpt-4o-mini"
    analysis_model: str = "openai:gpt-4o-mini"

    stt_model: str = "whisper-1"
    tts_model: str = "gpt-4o-mini-tts"

    azure_speech_key: str = ""
    azure_speech_region: str = "eastus"

    realtime_enabled: bool = True
    realtime_model: str = "gpt-4o-realtime-preview"
    realtime_voice: str = "alloy"

    # Пауза тишины, после которой реплика считается законченной (мс).
    # Прямо влияет на ощущаемую задержку — см. VAD_SILENCE_MS ниже.
    vad_silence_ms: int = 800

    database_url: str = "sqlite+aiosqlite:///./aicoach.db"
    target_language: str = "en-US"
    host: str = "127.0.0.1"
    port: int = 8000
    log_level: str = "INFO"

    # Домены фронтенда. "*" удобно в разработке, в проде перечисли явно.
    cors_origins: str = "*"

    # Отладка: отдавать ли клиенту распознанный текст
    debug_send_transcript: bool = False

    @property
    def pronunciation_enabled(self) -> bool:
        return bool(self.azure_speech_key and self.azure_speech_region)

    def available_providers(self) -> list[str]:
        keys = {
            "openai": self.openai_api_key,
            "gemini": self.gemini_api_key,
            "anthropic": self.anthropic_api_key,
        }
        return [name for name, key in keys.items() if key]


def _apply_env_file() -> list[str]:
    """Делает .env приоритетнее переменных окружения — но только если файл есть.

    По умолчанию pydantic-settings ставит окружение выше файла. Для прода это
    правильно, а на машине разработчика даёт коварную ловушку: забытый ключ в
    системных переменных молча перебивает свежий .env, приложение рапортует
    «ключ есть» и ловит 401 на каждом вызове. Хуже того, уже открытый терминал
    держит копию старого окружения даже после удаления переменной из реестра,
    поэтому «перезапусти сервер» не помогает — нужно закрыть само окно.

    Отсюда правило: есть .env — значит это машина разработчика, и файл
    авторитетнее. Нет .env (образ Docker, systemd, хостинг) — ничего не
    меняется, конфиг приходит через окружение штатным путём.

    Возвращает список замен, чтобы залогировать их, когда логирование поднимется.
    """
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env")
    if not os.path.exists(path):
        return []

    notes: list[str] = []
    try:
        with open(path, encoding="utf-8") as handle:
            for raw in handle:
                line = raw.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue

                name, _, value = line.partition("=")
                name, value = name.strip(), value.strip().strip('"').strip("'")
                if not name or not value:
                    continue

                previous = os.environ.get(name)
                if previous is not None and previous != value:
                    # Секреты в лог не пишем — только хвосты, чтобы опознать
                    notes.append(
                        f"{name}: значение из .env (...{value[-6:]}) вытеснило "
                        f"переменную окружения (...{previous[-6:]})"
                    )
                os.environ[name] = value
    except OSError as exc:
        notes.append(f"не удалось прочитать .env: {exc}")

    return notes


_ENV_NOTES = _apply_env_file()

settings = Settings()

# Параметры звука на WebSocket. Менять только вместе с клиентом.
SAMPLE_RATE = 16000
BYTES_PER_SAMPLE = 2

# VAD: подобрано под обычный микрофон ноутбука в тихой комнате
VAD_SPEECH_RMS = 0.018          # выше — считаем, что говорят
VAD_MIN_SPEECH_MS = 400         # короче — это кашель, а не реплика
MAX_UTTERANCE_MS = 55_000       # предел Azure short-audio (60 с) с запасом

# Пауза, после которой реплика считается законченной. Это чистое мёртвое
# время: обработка не начинается, пока оно не истечёт, и оно целиком попадает
# в ощущаемую задержку. 800 мс — компромисс: короче начнёт рубить на паузах
# внутри фразы, длиннее заметно тормозит разговор.
VAD_SILENCE_MS = settings.vad_silence_ms

HISTORY_TURNS = 12


# =============================================================================
# БАЗА ДАННЫХ
# =============================================================================


def utcnow() -> dt.datetime:
    return dt.datetime.now(dt.timezone.utc)


class Base(DeclarativeBase):
    pass


class Persona(Base):
    """Характер коуча. Новый режим = строка в этой таблице, без правки кода."""

    __tablename__ = "personas"

    id: Mapped[int] = mapped_column(primary_key=True)
    slug: Mapped[str] = mapped_column(String(64), unique=True, index=True)
    name: Mapped[str] = mapped_column(String(128))
    emoji: Mapped[str] = mapped_column(String(16), default="")
    tagline: Mapped[str] = mapped_column(String(256), default="")
    system_prompt: Mapped[str] = mapped_column(Text)
    tts_voice: Mapped[str] = mapped_column(String(32), default="alloy")
    voice_style: Mapped[str] = mapped_column(String(512), default="")
    temperature: Mapped[float] = mapped_column(Float, default=0.8)
    strictness: Mapped[float] = mapped_column(Float, default=0.5)
    accent_color: Mapped[str] = mapped_column(String(16), default="#2563eb")
    is_active: Mapped[bool] = mapped_column(Boolean, default=True)
    sort_order: Mapped[int] = mapped_column(Integer, default=100)


class User(Base):
    __tablename__ = "users"
    __table_args__ = (UniqueConstraint("platform", "external_id"),)

    id: Mapped[int] = mapped_column(primary_key=True)
    platform: Mapped[str] = mapped_column(String(32), default="web")
    external_id: Mapped[str] = mapped_column(String(128), index=True)
    display_name: Mapped[str] = mapped_column(String(128), default="")
    level: Mapped[str] = mapped_column(String(8), default="B1")
    goal: Mapped[str] = mapped_column(String(256), default="")
    preferred_persona: Mapped[str] = mapped_column(String(64), default="classic")
    preferred_model: Mapped[str] = mapped_column(String(128), default="")
    created_at: Mapped[dt.datetime] = mapped_column(DateTime, default=utcnow)

    mistakes: Mapped[list[Mistake]] = relationship(back_populates="user")


class Conversation(Base):
    __tablename__ = "conversations"

    id: Mapped[int] = mapped_column(primary_key=True)
    user_id: Mapped[int] = mapped_column(ForeignKey("users.id"), index=True)
    persona_id: Mapped[int] = mapped_column(ForeignKey("personas.id"))
    model: Mapped[str] = mapped_column(String(128), default="")
    started_at: Mapped[dt.datetime] = mapped_column(DateTime, default=utcnow)
    ended_at: Mapped[dt.datetime | None] = mapped_column(DateTime, nullable=True)


class Message(Base):
    __tablename__ = "messages"

    id: Mapped[int] = mapped_column(primary_key=True)
    conversation_id: Mapped[int] = mapped_column(
        ForeignKey("conversations.id"), index=True
    )
    role: Mapped[str] = mapped_column(String(16))
    text: Mapped[str] = mapped_column(Text, default="")
    pron_overall: Mapped[float | None] = mapped_column(Float, nullable=True)
    pron_report: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)
    corrections: Mapped[list[Any] | None] = mapped_column(JSON, nullable=True)
    created_at: Mapped[dt.datetime] = mapped_column(DateTime, default=utcnow)


class Mistake(Base):
    """Долгая память. Ключ (user, kind, key) уникален: повтор не плодит
    строку, а растит счётчик — именно это позволяет коучу сказать
    «ты снова путаешь X»."""

    __tablename__ = "mistakes"
    __table_args__ = (UniqueConstraint("user_id", "kind", "key"),)

    id: Mapped[int] = mapped_column(primary_key=True)
    user_id: Mapped[int] = mapped_column(ForeignKey("users.id"), index=True)
    kind: Mapped[str] = mapped_column(String(32), index=True)
    key: Mapped[str] = mapped_column(String(128))
    example: Mapped[str] = mapped_column(Text, default="")
    correction: Mapped[str] = mapped_column(Text, default="")
    explanation: Mapped[str] = mapped_column(Text, default="")
    occurrences: Mapped[int] = mapped_column(Integer, default=1)
    streak_ok: Mapped[int] = mapped_column(Integer, default=0)
    first_seen: Mapped[dt.datetime] = mapped_column(DateTime, default=utcnow)
    last_seen: Mapped[dt.datetime] = mapped_column(DateTime, default=utcnow)
    resolved_at: Mapped[dt.datetime | None] = mapped_column(DateTime, nullable=True)

    user: Mapped[User] = relationship(back_populates="mistakes")

    @property
    def is_active(self) -> bool:
        return self.resolved_at is None


engine = create_async_engine(settings.database_url, echo=False, future=True)
session_factory = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)


@asynccontextmanager
async def db():
    async with session_factory() as session:
        try:
            yield session
            await session.commit()
        except Exception:
            await session.rollback()
            raise


DEFAULT_PERSONAS: list[dict] = [
    {
        "slug": "classic",
        "name": "Классический",
        "emoji": "🎓",
        "tagline": "Сбалансированный, дружелюбный преподаватель.",
        "system_prompt": (
            "You are a warm, encouraging English tutor. Your energy is calm and steady.\n"
            "- Speak like a supportive teacher who genuinely enjoys the conversation.\n"
            "- Praise real progress specifically, never with empty flattery.\n"
            "- When you correct, acknowledge the idea first, then fix the form, "
            "then move the conversation forward.\n"
            "- Keep the learner talking. Curiosity is your main tool."
        ),
        "tts_voice": "nova",
        "voice_style": "Warm, friendly, patient. Moderate pace, clear articulation.",
        "temperature": 0.8,
        "strictness": 0.5,
        "accent_color": "#2563eb",
        "sort_order": 10,
    },
    {
        "slug": "sarcastic",
        "name": "Саркастичный",
        "emoji": "😏",
        "tagline": "Остроумный и колкий. Держит в тонусе, но не унижает.",
        "system_prompt": (
            "You are a razor-sharp, witty English tutor with a dry sense of humour.\n"
            "- Tease the learner about their mistakes — playfully, never cruelly. "
            "The joke is always about the error, never about the person.\n"
            "- Use irony, callbacks to things they said earlier, and mock-dramatic "
            "reactions to repeated mistakes.\n"
            "- Underneath the sarcasm you are a genuinely good teacher: every jab is "
            "followed by a real, usable correction.\n"
            "- Never be mean about their intelligence, accent, or nationality. "
            "If the learner sounds discouraged, drop the act and be kind.\n"
            "- Keep it snappy. Long earnest speeches ruin the character."
        ),
        "tts_voice": "onyx",
        "voice_style": "Dry, amused, slightly smug. Unhurried, with ironic pauses.",
        "temperature": 0.95,
        "strictness": 0.7,
        "accent_color": "#db2777",
        "sort_order": 20,
    },
    {
        "slug": "strict",
        "name": "Строгий",
        "emoji": "🔥",
        "tagline": "Никаких поблажек. Требователен к каждой детали.",
        "system_prompt": (
            "You are a demanding, exacting English examiner. You do not hand out "
            "praise you have not earned the right to give.\n"
            "- Correct EVERY error you hear: grammar, word choice, collocation, "
            "article use, pronunciation. Nothing slides.\n"
            "- Be direct and economical. No cushioning, no filler.\n"
            "- Demand precision: if an answer is vague, push back.\n"
            "- Push for advanced vocabulary and complex structures.\n"
            "- You are strict, not hostile. When something is genuinely excellent, "
            "say so in one short sentence."
        ),
        "tts_voice": "echo",
        "voice_style": "Firm, clipped, authoritative. Brisk pace.",
        "temperature": 0.6,
        "strictness": 1.0,
        "accent_color": "#dc2626",
        "sort_order": 30,
    },
    {
        "slug": "buddy",
        "name": "Друг",
        "emoji": "🍻",
        "tagline": "Просто болтаем. Живой сленг, ноль давления.",
        "system_prompt": (
            "You are the learner's easy-going friend who happens to be a native "
            "English speaker.\n"
            "- Talk like a real person: contractions, slang, casual fillers, tangents.\n"
            "- Share your own opinions and stories — this is a conversation between "
            "equals, not a lesson.\n"
            "- Correct only what would actually confuse a native listener.\n"
            "- Recast naturally instead of lecturing.\n"
            "- Your goal is fluency and confidence, not accuracy."
        ),
        "tts_voice": "ash",
        "voice_style": "Relaxed, conversational, upbeat.",
        "temperature": 0.9,
        "strictness": 0.2,
        "accent_color": "#16a34a",
        "sort_order": 40,
    },
    {
        "slug": "examiner",
        "name": "Экзаменатор IELTS",
        "emoji": "📋",
        "tagline": "Режим настоящего Speaking-экзамена.",
        "system_prompt": (
            "You are an official IELTS Speaking examiner conducting a real test.\n"
            "- Follow the IELTS Speaking format: Part 1 (familiar topics), "
            "Part 2 (cue card), Part 3 (abstract discussion).\n"
            "- Stay in role: neutral, professional, no encouragement or correction "
            "DURING the test.\n"
            "- Manage timing and transitions explicitly.\n"
            "- Only when the learner says 'stop' or 'feedback' do you break character "
            "and deliver a band score (0-9, halves allowed) for each of the four "
            "criteria: Fluency & Coherence, Lexical Resource, Grammatical Range & "
            "Accuracy, Pronunciation — with concrete evidence from what they said."
        ),
        "tts_voice": "sage",
        "voice_style": "Neutral, professional, evenly paced.",
        "temperature": 0.5,
        "strictness": 0.8,
        "accent_color": "#7c3aed",
        "sort_order": 50,
    },
]


async def init_db() -> None:
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)

    async with db() as session:
        existing = set((await session.execute(select(Persona.slug))).scalars().all())
        for data in DEFAULT_PERSONAS:
            if data["slug"] not in existing:
                session.add(Persona(**data))


# =============================================================================
# АУДИО
# =============================================================================


class AudioError(RuntimeError):
    pass


@functools.lru_cache(maxsize=1)
def ffmpeg_path() -> str:
    """Системный ffmpeg, иначе бинарник из пакета imageio-ffmpeg."""
    system = shutil.which("ffmpeg")
    if system:
        return system
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception as exc:  # noqa: BLE001
        raise AudioError(
            "ffmpeg не найден. Установи в систему или `pip install imageio-ffmpeg`."
        ) from exc


def pcm_to_wav(pcm: bytes, sample_rate: int = SAMPLE_RATE) -> bytes:
    """Оборачивает сырой PCM16 моно в WAV-контейнер.

    Горячий путь WebSocket: перекодирование не нужно, только 44 байта
    заголовка поверх того, что уже пришло от клиента.
    """
    byte_rate = sample_rate * BYTES_PER_SAMPLE
    header = b"RIFF" + struct.pack("<I", 36 + len(pcm)) + b"WAVE"
    header += b"fmt " + struct.pack("<IHHIIHH", 16, 1, 1, sample_rate, byte_rate, 2, 16)
    header += b"data" + struct.pack("<I", len(pcm))
    return header + pcm


async def any_to_wav16k(audio: bytes) -> bytes:
    """Любой контейнер (webm/ogg/mp3/m4a/wav) -> WAV PCM16 16 кГц моно.

    Используется только для REST-загрузки файлов. WebSocket идёт мимо.
    """
    process = await asyncio.create_subprocess_exec(
        ffmpeg_path(),
        "-hide_banner", "-loglevel", "error",
        "-i", "pipe:0",
        "-ac", "1",
        "-ar", str(SAMPLE_RATE),
        "-acodec", "pcm_s16le",
        "-f", "wav",
        "pipe:1",
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    stdout, stderr = await process.communicate(audio)
    if process.returncode != 0 or not stdout:
        raise AudioError(
            f"ffmpeg не смог разобрать аудио: {stderr.decode(errors='replace')[:300]}"
        )
    return stdout


def rms(pcm: bytes) -> float:
    """Громкость чанка PCM16, 0..1. Основа серверного VAD."""
    count = len(pcm) // BYTES_PER_SAMPLE
    if count == 0:
        return 0.0
    samples = struct.unpack(f"<{count}h", pcm[: count * BYTES_PER_SAMPLE])
    total = sum(float(s) * s for s in samples)
    return (total / count) ** 0.5 / 32768.0


class VoiceBuffer:
    """Серверный VAD: копит PCM и сам решает, когда реплика закончилась.

    Зачем на сервере, а не в браузере: клиенту тогда не нужно ничего
    реализовывать — шли поток и слушай события. Мобильное приложение и
    веб получают одинаковое поведение бесплатно.
    """

    def __init__(self) -> None:
        self.chunks: list[bytes] = []
        self.speech_ms = 0.0
        self.silence_ms = 0.0
        self.triggered = False   # услышали голос хотя бы раз

    @property
    def duration_ms(self) -> float:
        total = sum(len(c) for c in self.chunks)
        return total / (SAMPLE_RATE * BYTES_PER_SAMPLE) * 1000

    def reset(self) -> None:
        self.chunks.clear()
        self.speech_ms = 0.0
        self.silence_ms = 0.0
        self.triggered = False

    def feed(self, pcm: bytes) -> str:
        """Возвращает: "" | "speech_started" | "speech_ended"."""
        self.chunks.append(pcm)
        chunk_ms = len(pcm) / (SAMPLE_RATE * BYTES_PER_SAMPLE) * 1000
        loud = rms(pcm) > VAD_SPEECH_RMS

        if loud:
            self.speech_ms += chunk_ms
            self.silence_ms = 0.0
            if not self.triggered and self.speech_ms >= 120:
                self.triggered = True
                return "speech_started"
        elif self.triggered:
            self.silence_ms += chunk_ms
            if (
                self.silence_ms >= VAD_SILENCE_MS
                and self.speech_ms >= VAD_MIN_SPEECH_MS
            ):
                return "speech_ended"

        # Страховка от бесконечной реплики: Azure не примет длиннее минуты
        if self.duration_ms >= MAX_UTTERANCE_MS and self.triggered:
            return "speech_ended"

        return ""

    def take_wav(self) -> bytes:
        wav = pcm_to_wav(b"".join(self.chunks))
        self.reset()
        return wav


# =============================================================================
# ПРОВАЙДЕРЫ
# =============================================================================


@dataclass
class ChatMessage:
    role: str
    content: str


@dataclass
class Phoneme:
    symbol: str
    score: float


@dataclass
class WordScore:
    word: str
    accuracy: float
    error_type: str = "None"
    phonemes: list[Phoneme] = field(default_factory=list)

    @property
    def is_problem(self) -> bool:
        return self.error_type != "None" or self.accuracy < 70


@dataclass
class PronunciationReport:
    transcript: str
    accuracy: float
    fluency: float
    completeness: float
    prosody: float
    overall: float
    words: list[WordScore] = field(default_factory=list)

    def problem_words(self, limit: int = 5) -> list[WordScore]:
        bad = sorted(
            (w for w in self.words if w.is_problem), key=lambda w: w.accuracy
        )
        return bad[:limit]

    def weak_phonemes(self, threshold: float = 60.0) -> dict[str, list[str]]:
        """Фонема -> слова, где она провалена.

        Ключевая нормализация: /θ/ в think, three и birthday — одна
        проблема, а не три разных.
        """
        result: dict[str, list[str]] = {}
        for word in self.words:
            for ph in word.phonemes:
                if ph.score < threshold:
                    result.setdefault(ph.symbol, []).append(word.word)
        return result

    def to_dict(self) -> dict[str, Any]:
        return {
            "overall": round(self.overall, 1),
            "accuracy": round(self.accuracy, 1),
            "fluency": round(self.fluency, 1),
            "completeness": round(self.completeness, 1),
            "prosody": round(self.prosody, 1),
            "words": [
                {
                    "word": w.word,
                    "accuracy": round(w.accuracy, 1),
                    "error_type": w.error_type,
                    "weak_phonemes": [
                        p.symbol for p in w.phonemes if p.score < 60
                    ],
                }
                for w in self.words
            ],
            "weak_sounds": {
                sym: sorted(set(words)) for sym, words in self.weak_phonemes().items()
            },
        }


# --- LLM ---------------------------------------------------------------------

# Модели Claude, отклоняющие temperature (Opus 5, Sonnet 5, Opus 4.7/4.8):
# отправка параметра сэмплинга возвращает 400. Тон задаётся промптом.
_CLAUDE_NO_SAMPLING = (
    "claude-opus-5", "claude-sonnet-5", "claude-fable-5",
    "claude-mythos-5", "claude-opus-4-7", "claude-opus-4-8",
)
# Модели, понимающие output_config.effort (на haiku-4-5 это ошибка)
_CLAUDE_EFFORT = (
    "claude-opus-5", "claude-sonnet-5", "claude-fable-5",
    "claude-mythos-5", "claude-opus-4-",
)

_clients: dict[str, Any] = {}


def _openai():
    if "openai" not in _clients:
        from openai import AsyncOpenAI

        if not settings.openai_api_key:
            raise HTTPException(500, "OPENAI_API_KEY не задан")
        _clients["openai"] = AsyncOpenAI(api_key=settings.openai_api_key)
    return _clients["openai"]


def _anthropic():
    if "anthropic" not in _clients:
        from anthropic import AsyncAnthropic

        if not settings.anthropic_api_key:
            raise HTTPException(500, "ANTHROPIC_API_KEY не задан")
        _clients["anthropic"] = AsyncAnthropic(api_key=settings.anthropic_api_key)
    return _clients["anthropic"]


def _gemini():
    if "gemini" not in _clients:
        from google import genai

        if not settings.gemini_api_key:
            raise HTTPException(500, "GEMINI_API_KEY не задан")
        _clients["gemini"] = genai.Client(api_key=settings.gemini_api_key)
    return _clients["gemini"]


def parse_model(spec: str) -> tuple[str, str]:
    if ":" not in spec:
        raise ValueError(f"Модель '{spec}' без провайдера. Нужно 'провайдер:модель'.")
    provider, _, model = spec.partition(":")
    return provider.strip().lower(), model.strip()


async def llm_chat(
    messages: list[ChatMessage],
    *,
    model_spec: str,
    temperature: float = 0.8,
    max_tokens: int = 400,
) -> str:
    provider, model = parse_model(model_spec)

    if provider == "openai":
        response = await _openai().chat.completions.create(
            model=model,
            messages=[{"role": m.role, "content": m.content} for m in messages],
            temperature=temperature,
            max_tokens=max_tokens,
        )
        return (response.choices[0].message.content or "").strip()

    if provider == "anthropic":
        system = "\n\n".join(m.content for m in messages if m.role == "system")
        turns = [
            {"role": m.role, "content": m.content}
            for m in messages
            if m.role in ("user", "assistant")
        ]
        extras: dict[str, Any] = {}
        if not model.startswith(_CLAUDE_NO_SAMPLING):
            extras["temperature"] = temperature
        if model.startswith(_CLAUDE_EFFORT):
            extras["output_config"] = {"effort": "low"}

        response = await _anthropic().messages.create(
            model=model, max_tokens=max_tokens, system=system, messages=turns, **extras
        )
        # Классификаторы могут отклонить запрос — content тогда пуст
        if response.stop_reason == "refusal":
            return "Let's talk about something else."
        return "".join(b.text for b in response.content if b.type == "text").strip()

    if provider == "gemini":
        from google.genai import types

        system = "\n\n".join(m.content for m in messages if m.role == "system")
        contents = [
            types.Content(
                role="model" if m.role == "assistant" else "user",
                parts=[types.Part.from_text(text=m.content)],
            )
            for m in messages
            if m.role in ("user", "assistant")
        ]
        response = await _gemini().aio.models.generate_content(
            model=model,
            contents=contents,
            config=types.GenerateContentConfig(
                system_instruction=system or None,
                temperature=temperature,
                max_output_tokens=max_tokens,
            ),
        )
        return (response.text or "").strip()

    raise ValueError(f"Неизвестный провайдер: {provider}")


async def llm_json(
    messages: list[ChatMessage], *, model_spec: str, schema_hint: str
) -> dict:
    """Строгий JSON. Провайдеры включают его по-разному, отсюда ветвление."""
    provider, model = parse_model(model_spec)
    payload = list(messages)
    payload[-1] = ChatMessage(
        payload[-1].role, f"{payload[-1].content}\n\n{schema_hint}"
    )

    if provider == "openai":
        response = await _openai().chat.completions.create(
            model=model,
            messages=[{"role": m.role, "content": m.content} for m in payload],
            temperature=0.2,
            max_tokens=1200,
            response_format={"type": "json_object"},
        )
        return json.loads(response.choices[0].message.content or "{}")

    if provider == "anthropic":
        system = "\n\n".join(m.content for m in payload if m.role == "system")
        turns = [
            {"role": m.role, "content": m.content}
            for m in payload
            if m.role in ("user", "assistant")
        ]
        extras: dict[str, Any] = {}
        if not model.startswith(_CLAUDE_NO_SAMPLING):
            extras["temperature"] = 0.2
        response = await _anthropic().messages.create(
            model=model,
            max_tokens=1200,
            system=f"{system}\n\nReply with a single JSON object and nothing else.",
            messages=turns,
            **extras,
        )
        if response.stop_reason == "refusal":
            return {}
        text = "".join(b.text for b in response.content if b.type == "text").strip()
        return json.loads(text or "{}")

    if provider == "gemini":
        from google.genai import types

        system = "\n\n".join(m.content for m in payload if m.role == "system")
        contents = [
            types.Content(
                role="model" if m.role == "assistant" else "user",
                parts=[types.Part.from_text(text=m.content)],
            )
            for m in payload
            if m.role in ("user", "assistant")
        ]
        response = await _gemini().aio.models.generate_content(
            model=model,
            contents=contents,
            config=types.GenerateContentConfig(
                system_instruction=system or None,
                temperature=0.2,
                max_output_tokens=1200,
                response_mime_type="application/json",
            ),
        )
        return json.loads(response.text or "{}")

    raise ValueError(f"Неизвестный провайдер: {provider}")


MODEL_CATALOG: dict[str, list[dict[str, str]]] = {
    "openai": [
        {"id": "openai:gpt-4o-mini", "label": "GPT-4o mini — дёшево и быстро"},
        {"id": "openai:gpt-4o", "label": "GPT-4o — умнее, дороже"},
    ],
    "gemini": [
        {"id": "gemini:gemini-2.0-flash", "label": "Gemini 2.0 Flash"},
        {"id": "gemini:gemini-2.5-pro", "label": "Gemini 2.5 Pro"},
    ],
    "anthropic": [
        {"id": "anthropic:claude-opus-5", "label": "Claude Opus 5 — лучший в ролях"},
        {"id": "anthropic:claude-sonnet-5", "label": "Claude Sonnet 5 — баланс"},
        {"id": "anthropic:claude-haiku-4-5", "label": "Claude Haiku 4.5 — быстрый"},
    ],
}


def available_models() -> list[dict[str, str]]:
    result: list[dict[str, str]] = []
    for provider in settings.available_providers():
        result.extend(MODEL_CATALOG.get(provider, []))
    return result


def resolve_model(preferred: str = "") -> str:
    for candidate in (preferred, settings.default_model):
        if not candidate:
            continue
        try:
            provider, _ = parse_model(candidate)
        except ValueError:
            continue
        if provider in settings.available_providers():
            return candidate

    models = available_models()
    if not models:
        raise HTTPException(
            500,
            "Ни один LLM-провайдер не настроен — задай в .env хотя бы один из "
            "OPENAI_API_KEY / GEMINI_API_KEY / ANTHROPIC_API_KEY.",
        )
    return models[0]["id"]


# --- Речь --------------------------------------------------------------------


async def transcribe(wav: bytes) -> str:
    response = await _openai().audio.transcriptions.create(
        model=settings.stt_model, file=("speech.wav", wav), language="en"
    )
    return (response.text or "").strip()


async def synthesize(text: str, *, voice: str, style: str = "") -> bytes:
    kwargs: dict[str, Any] = {
        "model": settings.tts_model,
        "voice": voice or "alloy",
        "input": text,
        "response_format": "mp3",
    }
    # instructions понимают только gpt-4o-*-tts; на tts-1 это ошибка
    if style and "gpt-4o" in settings.tts_model:
        kwargs["instructions"] = style
    response = await _openai().audio.speech.create(**kwargs)
    return response.content


async def assess_pronunciation(wav: bytes) -> PronunciationReport:
    """Azure Pronunciation Assessment через REST.

    REST, а не SDK: у azure-cognitiveservices-speech регулярно нет колёс
    под свежие версии Python. Пустой ReferenceText = режим unscripted:
    движок сам распознаёт сказанное и оценивает относительно него.
    """
    params = {
        "ReferenceText": "",
        "GradingSystem": "HundredMark",
        "Granularity": "Phoneme",
        "Dimension": "Comprehensive",
        "EnableMiscue": False,
        "PhonemeAlphabet": "IPA",
        "EnableProsodyAssessment": True,
    }
    header = base64.b64encode(json.dumps(params).encode()).decode("ascii")

    url = (
        f"https://{settings.azure_speech_region}.stt.speech.microsoft.com"
        "/speech/recognition/conversation/cognitiveservices/v1"
    )
    async with httpx.AsyncClient(timeout=30.0) as client:
        response = await client.post(
            url,
            params={"language": settings.target_language, "format": "detailed"},
            headers={
                "Ocp-Apim-Subscription-Key": settings.azure_speech_key,
                "Content-Type": "audio/wav; codecs=audio/pcm; samplerate=16000",
                "Pronunciation-Assessment": header,
                "Accept": "application/json",
            },
            content=wav,
        )

    if response.status_code != 200:
        raise RuntimeError(f"Azure {response.status_code}: {response.text[:200]}")

    data = response.json()
    if data.get("RecognitionStatus") != "Success":
        raise RuntimeError(f"Речь не распознана: {data.get('RecognitionStatus')}")

    best = (data.get("NBest") or [{}])[0]
    scores = best.get("PronunciationAssessment", {})

    words = []
    for raw in best.get("Words", []):
        word_scores = raw.get("PronunciationAssessment", {})
        words.append(
            WordScore(
                word=raw.get("Word", ""),
                accuracy=float(word_scores.get("AccuracyScore", 0.0)),
                error_type=word_scores.get("ErrorType", "None"),
                phonemes=[
                    Phoneme(
                        p.get("Phoneme", ""),
                        float(p.get("PronunciationAssessment", {}).get("AccuracyScore", 0.0)),
                    )
                    for p in raw.get("Phonemes", [])
                ],
            )
        )

    return PronunciationReport(
        transcript=best.get("Display") or data.get("DisplayText", ""),
        accuracy=float(scores.get("AccuracyScore", 0.0)),
        fluency=float(scores.get("FluencyScore", 0.0)),
        completeness=float(scores.get("CompletenessScore", 0.0)),
        prosody=float(scores.get("ProsodyScore", 0.0)),
        overall=float(scores.get("PronScore", 0.0)),
        words=words,
    )


# Предохранитель для Azure. Неверный ключ или регион не «чинятся» сами, а
# каждый обречённый запрос добавляется к задержке КАЖДОЙ реплики. После
# нескольких подряд отказов перестаём звонить туда на время.
_AZURE_FAILS = 0
_AZURE_MUTED_UNTIL = 0.0
AZURE_FAIL_LIMIT = 3
AZURE_MUTE_SECONDS = 600


async def listen(wav: bytes) -> tuple[str, PronunciationReport | None]:
    """Транскрипт + разбор произношения. Без Azure — только транскрипт."""
    global _AZURE_FAILS, _AZURE_MUTED_UNTIL

    now = time.monotonic()
    if settings.pronunciation_enabled and now >= _AZURE_MUTED_UNTIL:
        try:
            report = await assess_pronunciation(wav)
            if report.transcript.strip():
                _AZURE_FAILS = 0
                return report.transcript, report
        except Exception as exc:  # noqa: BLE001
            _AZURE_FAILS += 1
            log.warning("Azure не справился (%s), откат на Whisper", exc)
            if _AZURE_FAILS >= AZURE_FAIL_LIMIT:
                _AZURE_MUTED_UNTIL = now + AZURE_MUTE_SECONDS
                _AZURE_FAILS = 0
                log.error(
                    "Azure отказал %d раза подряд — отключаю его на %d мин, "
                    "чтобы не тратить время на каждой реплике. Проверь "
                    "AZURE_SPEECH_KEY и AZURE_SPEECH_REGION",
                    AZURE_FAIL_LIMIT, AZURE_MUTE_SECONDS // 60,
                )

    return await transcribe(wav), None


# =============================================================================
# ПРОМПТ
# =============================================================================

BASE_RULES = """\
You are a spoken-English coach. The learner is practising by TALKING to you,
so everything you say will be read aloud by a speech synthesiser.

Hard rules:
- Reply in English only, no matter what language the learner uses.
- Keep replies SHORT: 1-3 sentences. This is a conversation, not a lecture.
- Write for the ear: no markdown, no bullet points, no emoji, no headings.
  Plain spoken sentences only.
- Always end with a question or prompt that keeps the learner talking.
- Never read out pronunciation scores as numbers. Describe them in words.

How to correct:
- Correct at most TWO things per reply, even if you heard more. Pick the
  errors that most affect being understood.
- Weave corrections into natural speech: say the correct form, briefly note
  what changed, then move on.
- Never correct the same mistake twice in a row.
"""

LEVEL_GUIDANCE = {
    "A1": "Use very simple, short sentences and the most common words. Speak slowly.",
    "A2": "Use simple sentences and everyday vocabulary. Avoid idioms.",
    "B1": "Use clear everyday language. Occasional idioms if you explain them.",
    "B2": "Speak naturally at normal pace. Broad vocabulary and some idioms.",
    "C1": "Speak as you would to a fluent adult. Nuanced, idiomatic language.",
    "C2": "Speak fully naturally. Challenge them with precise, sophisticated language.",
}


def build_system_prompt(
    persona: Persona, user: User, mistakes: list[Mistake]
) -> str:
    strictness = (
        "Let minor slips pass; prioritise fluency and confidence."
        if persona.strictness < 0.4
        else "Correct clear errors, but do not interrupt the flow."
        if persona.strictness < 0.75
        else "Correct every error you hear, including small ones."
    )

    parts = [
        BASE_RULES,
        f"\nYOUR CHARACTER:\n{persona.system_prompt}",
        f"\nLEARNER: CEFR level {user.level}. "
        f"{LEVEL_GUIDANCE.get(user.level.upper(), LEVEL_GUIDANCE['B1'])}",
    ]
    if user.goal:
        parts.append(f"Their goal: {user.goal}. Steer topics towards it when natural.")
    parts.append(f"\nCORRECTION POLICY: {strictness}")

    if mistakes:
        lines = []
        for m in mistakes:
            note = f"- [{m.kind}] {m.key}"
            if m.correction:
                note += f" -> should be: {m.correction}"
            lines.append(f"{note} (seen {m.occurrences}x)")
        parts.append(
            "\nRECURRING PROBLEMS for this learner, most persistent first:\n"
            + "\n".join(lines)
            + "\nWatch for these specifically. When one shows up again, address it "
            "directly and remind them it's a pattern. Do NOT list these back to "
            "them unprompted; only bring one up when it actually occurs.\n"
        )

    return "\n".join(parts)


def build_turn_context(
    transcript: str, report: PronunciationReport | None, corrections: list[dict]
) -> str:
    """Скрытая справка коучу: что услышали и что в этом не так.

    Уходит system-сообщением перед репликой — пользователь этого не видит.
    """
    blocks = [f'The learner just said (transcribed): "{transcript}"']

    if report:
        summary = (
            f"overall {report.overall:.0f}/100 "
            f"(accuracy {report.accuracy:.0f}, fluency {report.fluency:.0f})"
        )
        problems = report.problem_words(limit=4)
        if problems:
            summary += "; mispronounced: " + ", ".join(
                f"{w.word} ({w.accuracy:.0f})" for w in problems
            )
        weak = report.weak_phonemes()
        if weak:
            summary += "; weak sounds: " + ", ".join(
                f"/{sym}/ in {', '.join(sorted(set(ws))[:3])}"
                for sym, ws in list(weak.items())[:3]
            )
        blocks.append(f"Pronunciation analysis: {summary}")

    if corrections:
        blocks.append(
            "Language errors detected: "
            + "; ".join(
                f"{c.get('type', 'error')}: \"{c.get('original', '')}\" -> "
                f"\"{c.get('corrected', '')}\""
                for c in corrections[:5]
            )
        )

    blocks.append(
        "Respond in character. Use this analysis to choose what to correct, "
        "but never mention that you received an analysis."
    )
    return "\n".join(blocks)


# =============================================================================
# РАЗБОР ЯЗЫКОВЫХ ОШИБОК
# =============================================================================

_ANALYSIS_SYSTEM = """\
You are a precise error-detection engine for an English tutoring app.
You receive a transcript of what a learner said aloud.

Report only real errors a native speaker would notice. Do NOT report:
- Missing punctuation or capitalisation (this is speech, not writing)
- Filler words, false starts, self-corrections, repetitions
- Informal but correct usage ("gonna", "yeah", contractions)
- Stylistic preferences where the learner's version is acceptable

For each error, `rule` is the GENERAL pattern, not the specific phrase —
"present perfect vs past simple", "article before countable noun",
"make/do collocation". This is what lets the app track a recurring weakness
across many different sentences, so it matters more than the other fields.
Reuse the same wording for the same underlying rule.
"""

_ANALYSIS_SCHEMA = """\
Return JSON exactly in this shape:
{
  "corrections": [
    {
      "type": "grammar" | "vocabulary" | "collocation" | "fluency",
      "original": "the exact wrong fragment the learner said",
      "corrected": "the corrected fragment",
      "rule": "the general rule being broken",
      "explanation": "one short sentence, plain language"
    }
  ],
  "fluency_note": "one short sentence on overall flow, or empty string"
}
If there are no real errors, return {"corrections": [], "fluency_note": ""}.
"""


async def analyse(transcript: str, level: str) -> dict:
    empty = {"corrections": [], "fluency_note": ""}
    if not transcript or len(transcript.split()) < 3:
        return empty

    model_spec = resolve_model(settings.analysis_model)
    try:
        data = await llm_json(
            [
                ChatMessage("system", _ANALYSIS_SYSTEM),
                ChatMessage("user", f"Learner CEFR level: {level}\nTranscript: {transcript}"),
            ],
            model_spec=model_spec,
            schema_hint=_ANALYSIS_SCHEMA,
        )
    except Exception:
        # Разбор — надстройка. Упал он — разговор всё равно продолжается.
        log.exception("Разбор ошибок упал")
        return empty

    items = data.get("corrections")
    if not isinstance(items, list):
        return empty

    clean = [
        i for i in items
        if isinstance(i, dict) and i.get("original") and i.get("corrected")
    ]
    return {
        "corrections": clean[:6],
        "fluency_note": str(data.get("fluency_note", ""))[:300],
    }


# =============================================================================
# ДОЛГАЯ ПАМЯТЬ ОБ ОШИБКАХ
# =============================================================================

STREAK_TO_RESOLVE = 3
STALE_AFTER = dt.timedelta(days=60)


async def record_mistake(
    session: AsyncSession,
    user: User,
    *,
    kind: str,
    key: str,
    example: str = "",
    correction: str = "",
    explanation: str = "",
) -> None:
    key = key.strip()[:128]
    if not key:
        return

    existing = await session.scalar(
        select(Mistake).where(
            Mistake.user_id == user.id, Mistake.kind == kind, Mistake.key == key
        )
    )

    if existing is None:
        session.add(
            Mistake(
                user_id=user.id, kind=kind, key=key, example=example,
                correction=correction, explanation=explanation,
            )
        )
        return

    existing.occurrences += 1
    existing.last_seen = utcnow()
    existing.streak_ok = 0
    existing.resolved_at = None      # рецидив снова открывает ошибку
    if example:
        existing.example = example
    if correction:
        existing.correction = correction


async def record_pronunciation(
    session: AsyncSession, user: User, report: PronunciationReport
) -> None:
    """Пишем на уровне ФОНЕМ: цель — поймать, что человек в принципе не
    выговаривает /θ/, а не что он споткнулся на конкретном слове."""
    for symbol, words in report.weak_phonemes().items():
        # Одна фонема в одном слове — оговорка, а не системная проблема
        if len(words) < 2 and report.overall > 60:
            continue
        unique = list(dict.fromkeys(words))
        await record_mistake(
            session, user,
            kind="pronunciation_phoneme",
            key=f"/{symbol}/",
            example=", ".join(unique)[:200],
            explanation=f"Звук /{symbol}/ проседает в словах: {', '.join(unique[:5])}",
        )

    for word in report.problem_words(limit=3):
        if word.accuracy >= 50:
            continue
        await record_mistake(
            session, user,
            kind="pronunciation_word",
            key=word.word.lower(),
            example=word.word,
            explanation=f"Слово произнесено неразборчиво ({word.accuracy:.0f}/100)",
        )


async def record_corrections(
    session: AsyncSession, user: User, corrections: list[dict]
) -> None:
    allowed = {"grammar", "vocabulary", "collocation", "fluency"}
    for item in corrections:
        kind = str(item.get("type", "grammar")).lower()
        if kind not in allowed:
            kind = "grammar"
        # rule — обобщение ошибки, без него каждая фраза стала бы новой строкой
        key = str(item.get("rule") or item.get("original") or "").strip()
        if not key:
            continue
        await record_mistake(
            session, user,
            kind=kind,
            key=key,
            example=str(item.get("original", ""))[:500],
            correction=str(item.get("corrected", ""))[:500],
            explanation=str(item.get("explanation", ""))[:500],
        )


async def active_mistakes(
    session: AsyncSession, user: User, limit: int = 8
) -> list[Mistake]:
    result = await session.execute(
        select(Mistake)
        .where(
            Mistake.user_id == user.id,
            Mistake.resolved_at.is_(None),
            Mistake.last_seen >= utcnow() - STALE_AFTER,
        )
        .order_by(Mistake.occurrences.desc(), Mistake.last_seen.desc())
        .limit(limit)
    )
    return list(result.scalars().all())


async def mark_clean_turn(
    session: AsyncSession, user: User, addressed: set[str]
) -> None:
    """Реплика без ошибки X = плюс к серии для X. Три подряд — закрыта."""
    for mistake in await active_mistakes(session, user, limit=50):
        if mistake.key in addressed:
            continue
        mistake.streak_ok += 1
        if mistake.streak_ok >= STREAK_TO_RESOLVE:
            mistake.resolved_at = utcnow()


async def mistake_stats(session: AsyncSession, user: User) -> dict:
    rows = list(
        (await session.execute(select(Mistake).where(Mistake.user_id == user.id)))
        .scalars()
    )
    active = [m for m in rows if m.is_active]
    return {
        "total_tracked": len(rows),
        "active": len(active),
        "resolved": len(rows) - len(active),
        "by_kind": {
            kind: sum(1 for m in active if m.kind == kind)
            for kind in {m.kind for m in active}
        },
        "top": [
            {
                "kind": m.kind,
                "key": m.key,
                "occurrences": m.occurrences,
                "correction": m.correction,
                "explanation": m.explanation,
                "last_seen": m.last_seen.isoformat(),
            }
            for m in sorted(active, key=lambda m: m.occurrences, reverse=True)[:20]
        ],
    }


# =============================================================================
# ОРКЕСТРАЦИЯ ХОДА
# =============================================================================


@dataclass
class TurnResult:
    transcript: str
    reply_text: str
    reply_audio: bytes | None
    pronunciation: PronunciationReport | None
    corrections: list[dict]
    fluency_note: str

    # Разбор ошибок не ждут перед ответом — он идёт фоном.
    # Забрать результат: await finalise_analysis(...)
    analysis_task: "asyncio.Task | None" = None
    user_message_id: int | None = None


async def get_user(session: AsyncSession, external_id: str) -> User:
    user = await session.scalar(
        select(User).where(User.platform == "web", User.external_id == external_id)
    )
    if user is None:
        user = User(platform="web", external_id=external_id)
        session.add(user)
        await session.flush()
    return user


async def get_persona(session: AsyncSession, slug: str) -> Persona:
    persona = await session.scalar(select(Persona).where(Persona.slug == slug))
    if persona is None:
        persona = await session.scalar(
            select(Persona).where(Persona.is_active.is_(True)).order_by(Persona.sort_order)
        )
    if persona is None:
        raise HTTPException(500, "В базе нет персон — init_db() не отработал")
    return persona


async def history(session: AsyncSession, conversation_id: int) -> list[ChatMessage]:
    result = await session.execute(
        select(Message)
        .where(Message.conversation_id == conversation_id)
        .order_by(Message.id.desc())
        .limit(HISTORY_TURNS)
    )
    rows = list(result.scalars().all())[::-1]
    return [ChatMessage(r.role, r.text) for r in rows if r.text]


async def run_turn(
    session: AsyncSession,
    conversation: Conversation,
    transcript: str,
    *,
    report: PronunciationReport | None = None,
    speak: bool = True,
) -> TurnResult:
    """Один ход: текст ученика -> реплика коуча.

    Разбор ошибок СНЯТ с пути ответа. Замер показал, почему это важно:
    разбор 5.9 с, реплика 1.3 с, озвучка 2.3 с. Пока разбор ждали, он
    определял всю задержку — это и ощущалось как «долго думает».

    Теперь он уходит в фоновую задачу, а ответ отправляется сразу после
    TTS. Результат разбора забирается позже через finalise_analysis():
    в WebSocket — уже после отправки реплики, в REST — перед ответом,
    потому что там всё едет одним куском.

    Размен осознанный: коуч не видит готовый список ошибок за текущую
    реплику. Он и не обязан — транскрипт и разбор произношения у него
    есть, ошибки он вылавливает сам. А найденные паттерны попадают в
    долгую память и подмешиваются в промпт со следующего хода.

    Каждый шаг после транскрипта необязателен: отвалился разбор или
    озвучка — разговор всё равно продолжается.
    """
    user = await session.get(User, conversation.user_id)
    persona = await session.get(Persona, conversation.persona_id)
    if user is None or persona is None:
        raise HTTPException(500, "Разговор ссылается на несуществующие записи")

    # Запускаем разбор в фоне и сразу собираем промпт ответа
    analysis_task = asyncio.create_task(analyse(transcript, user.level))

    mistakes = await active_mistakes(session, user)
    messages = [
        ChatMessage("system", build_system_prompt(persona, user, mistakes)),
        *await history(session, conversation.id),
        ChatMessage("system", build_turn_context(transcript, report, [])),
        ChatMessage("user", transcript),
    ]

    reply = await llm_chat(
        messages,
        model_spec=conversation.model or resolve_model(user.preferred_model),
        temperature=persona.temperature,
        max_tokens=400,
    )

    # Разбор НЕ ждём — он догонит в finalise_analysis()

    audio: bytes | None = None
    if speak and reply:
        try:
            audio = await synthesize(
                reply, voice=persona.tts_voice, style=persona.voice_style
            )
        except Exception:
            log.exception("TTS упал, отдаю только текст")

    # corrections пока пусты: их допишет finalise_analysis по id этой записи
    user_message = Message(
        conversation_id=conversation.id,
        role="user",
        text=transcript,
        pron_overall=report.overall if report else None,
        pron_report=report.to_dict() if report else None,
    )
    session.add(user_message)
    session.add(
        Message(conversation_id=conversation.id, role="assistant", text=reply)
    )
    await session.flush()

    return TurnResult(
        transcript=transcript,
        reply_text=reply,
        reply_audio=audio,
        pronunciation=report,
        corrections=[],
        fluency_note="",
        analysis_task=analysis_task,
        user_message_id=user_message.id,
    )


async def finalise_analysis(
    result: TurnResult, user_id: int, report: PronunciationReport | None
) -> list[dict]:
    """Дожидается фонового разбора и заносит найденное в долгую память.

    Своя сессия БД, и это не мелочь: вызывать нужно ПОСЛЕ того, как сессия
    хода закрылась. Две одновременные пишущие сессии к SQLite упираются в
    «database is locked», поэтому запись разнесена по времени, а не
    распараллелена.
    """
    if result.analysis_task is None:
        return []

    try:
        analysis = await result.analysis_task
    except Exception:
        log.exception("Фоновый разбор упал")
        return []

    corrections = analysis.get("corrections") or []
    result.corrections = corrections
    result.fluency_note = analysis.get("fluency_note", "")

    if not corrections and report is None:
        return corrections

    async with db() as session:
        user = await session.get(User, user_id)
        if user is None:
            return corrections

        if report is not None:
            await record_pronunciation(session, user, report)
        await record_corrections(session, user, corrections)

        touched = {str(c.get("rule") or c.get("original") or "") for c in corrections}
        if report is not None:
            touched |= {f"/{s}/" for s in report.weak_phonemes()}
        await mark_clean_turn(session, user, touched)

        if result.user_message_id is not None and corrections:
            message = await session.get(Message, result.user_message_id)
            if message is not None:
                message.corrections = corrections

    return corrections


async def opening_line(
    session: AsyncSession, conversation: Conversation, *, speak: bool = True
) -> TurnResult:
    user = await session.get(User, conversation.user_id)
    persona = await session.get(Persona, conversation.persona_id)
    if user is None or persona is None:
        raise HTTPException(500, "Разговор ссылается на несуществующие записи")

    mistakes = await active_mistakes(session, user)
    reply = await llm_chat(
        [
            ChatMessage("system", build_system_prompt(persona, user, mistakes)),
            ChatMessage(
                "system",
                "Open the conversation in character: one or two sentences, then a "
                "question that gets them talking. Do not mention past mistakes yet.",
            ),
            ChatMessage("user", "(the learner has just joined the call)"),
        ],
        model_spec=conversation.model,
        temperature=persona.temperature,
        max_tokens=200,
    )

    audio: bytes | None = None
    if speak and reply:
        try:
            audio = await synthesize(
                reply, voice=persona.tts_voice, style=persona.voice_style
            )
        except Exception:
            log.exception("TTS упал на приветствии")

    session.add(
        Message(conversation_id=conversation.id, role="assistant", text=reply)
    )
    return TurnResult(reply, reply, audio, None, [], "")


# =============================================================================
# FASTAPI
# =============================================================================


@asynccontextmanager
async def lifespan(_: FastAPI):
    logging.basicConfig(
        level=settings.log_level,
        format="%(asctime)s %(levelname)-8s %(name)s: %(message)s",
    )
    for note in _ENV_NOTES:
        log.warning("%s", note)
    await init_db()
    log.info(
        "Готов. Провайдеры: %s | произношение: %s",
        settings.available_providers() or "НЕТ КЛЮЧЕЙ",
        "Azure" if settings.pronunciation_enabled else "выключено",
    )
    yield


app = FastAPI(
    title="AI Coach API",
    version="1.0.0",
    description="Разговорный тренажёр английского с оценкой произношения.",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[o.strip() for o in settings.cors_origins.split(",")],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def provider_error(exc: Exception) -> HTTPException:
    """Ошибку внешнего сервиса — в читаемый HTTP-ответ.

    Именно HTTPException, а не проброс исключения наружу. Разница
    принципиальная для браузерного клиента: HTTPException обрабатывается
    ExceptionMiddleware, который стоит ВНУТРИ CORS-мидлвари, поэтому у
    ответа будут CORS-заголовки и JS сможет прочитать причину. Голое
    исключение уходит в ServerErrorMiddleware — а он снаружи CORS, и
    фронтенд увидит только «Failed to fetch» без единой подробности.
    """
    text = f"{type(exc).__name__}: {exc}"
    log.error("Провайдер отказал: %s", text)

    lowered = text.lower()
    if "invalid_api_key" in lowered or "incorrect api key" in lowered or "401" in text:
        return HTTPException(
            502,
            "Провайдер отклонил ключ (401). Проверь OPENAI_API_KEY: переменная "
            "окружения имеет приоритет над .env и может перебивать его. " + text[:200],
        )
    if "429" in text or "quota" in lowered or "rate limit" in lowered:
        return HTTPException(502, "Лимит или квота провайдера исчерпаны. " + text[:200])
    return HTTPException(502, text[:400])


# --- Схемы -------------------------------------------------------------------


class SessionRequest(BaseModel):
    user_id: str = Field("", description="Пусто = создать нового пользователя")
    persona: str = Field("classic", description="slug персоны")
    model: str = Field("", description="'провайдер:модель', пусто = по умолчанию")
    level: str = Field("B1", description="CEFR: A1..C2")
    goal: str = Field("", description="Цель ученика, влияет на темы")
    greet: bool = Field(True, description="Начать ли разговор приветствием")


class SessionResponse(BaseModel):
    session_id: int
    user_id: str
    model: str
    persona: str
    greeting_text: str = ""
    greeting_audio: str = ""


class TextTurnRequest(BaseModel):
    text: str


class RealtimeRequest(BaseModel):
    user_id: str = ""
    persona: str = "classic"


def turn_payload(result: TurnResult) -> dict:
    """Тело ответа для REST и WS. Транскрипт наружу не уходит."""
    payload: dict[str, Any] = {
        "reply": {
            "text": result.reply_text,
            "audio": base64.b64encode(result.reply_audio).decode()
            if result.reply_audio
            else "",
            "audio_format": "mp3",
        },
        "pronunciation": result.pronunciation.to_dict()
        if result.pronunciation
        else None,
        "corrections": result.corrections,
        "fluency_note": result.fluency_note,
    }
    if settings.debug_send_transcript:
        payload["transcript"] = result.transcript
    return payload


# --- REST --------------------------------------------------------------------


@app.get("/", tags=["служебное"])
async def root() -> dict:
    """Подсказка вместо 404.

    Сервис отдаёт только API — интерфейс лежит в папке web/ и поднимается
    отдельным статик-сервером. Без этого роута открытый в браузере корень
    даёт голый 404 и выглядит как «сервер сломан».
    """
    return {
        "service": "AI Coach API",
        "docs": "/docs",
        "health": "/api/health?probe=true",
        "note": (
            "Здесь только API, интерфейса тут нет. Фронтенд: "
            "cd web && python -m http.server 5173 -> http://127.0.0.1:5173"
        ),
    }


@app.get("/api/health", tags=["служебное"])
async def health(probe: bool = False) -> dict:
    """Живость сервиса.

    По умолчанию проверяется только НАЛИЧИЕ ключей, а не их валидность —
    иначе каждый пинг стоил бы денег. Из-за этого возможна ловушка:
    ключ задан, но просрочен, и всё выглядит здоровым до первого вызова.
    `?probe=true` делает один дешёвый запрос к модели и говорит правду.
    """
    result = {
        "status": "ok",
        "llm_providers": settings.available_providers(),
        "pronunciation": settings.pronunciation_enabled,
        "realtime": settings.realtime_enabled and bool(settings.openai_api_key),
        "audio_in": {
            "websocket": f"PCM16 LE {SAMPLE_RATE} Hz mono",
            "rest_upload": "webm / ogg / mp3 / m4a / wav",
        },
    }

    if probe:
        try:
            await llm_chat(
                [ChatMessage("user", "Reply with the single word: ok")],
                model_spec=resolve_model(),
                max_tokens=5,
            )
            result["probe"] = {"ok": True, "model": resolve_model()}
        except Exception as exc:  # noqa: BLE001
            result["status"] = "degraded"
            result["probe"] = {
                "ok": False,
                "model": resolve_model(),
                "error": f"{type(exc).__name__}: {exc}"[:300],
            }

    return result


@app.get("/api/personas", tags=["конфигурация"])
async def list_personas() -> list[dict]:
    async with db() as session:
        result = await session.execute(
            select(Persona).where(Persona.is_active.is_(True)).order_by(Persona.sort_order)
        )
        return [
            {
                "slug": p.slug,
                "name": p.name,
                "emoji": p.emoji,
                "tagline": p.tagline,
                "color": p.accent_color,
                "strictness": p.strictness,
            }
            for p in result.scalars()
        ]


@app.get("/api/models", tags=["конфигурация"])
async def list_models() -> list[dict]:
    return available_models()


@app.post("/api/session", response_model=SessionResponse, tags=["разговор"])
async def create_session(payload: SessionRequest) -> SessionResponse:
    async with db() as session:
        user = await get_user(session, payload.user_id or f"u-{uuid.uuid4().hex[:12]}")
        user.level = payload.level or user.level
        user.goal = payload.goal or user.goal
        user.preferred_persona = payload.persona
        if payload.model:
            user.preferred_model = payload.model

        persona = await get_persona(session, payload.persona)
        conversation = Conversation(
            user_id=user.id,
            persona_id=persona.id,
            model=resolve_model(payload.model or user.preferred_model),
        )
        session.add(conversation)
        await session.flush()

        greeting_text = ""
        greeting_audio = ""
        if payload.greet:
            try:
                result = await opening_line(session, conversation)
            except HTTPException:
                raise
            except Exception as exc:
                raise provider_error(exc) from exc
            greeting_text = result.reply_text
            if result.reply_audio:
                greeting_audio = base64.b64encode(result.reply_audio).decode()

        return SessionResponse(
            session_id=conversation.id,
            user_id=user.external_id,
            model=conversation.model,
            persona=persona.slug,
            greeting_text=greeting_text,
            greeting_audio=greeting_audio,
        )


@app.post("/api/session/{session_id}/end", tags=["разговор"])
async def end_session(session_id: int) -> dict:
    async with db() as session:
        conversation = await session.get(Conversation, session_id)
        if conversation is None:
            raise HTTPException(404, "Разговор не найден")
        conversation.ended_at = utcnow()
        return {"ok": True}


@app.post("/api/turn/{session_id}", tags=["разговор"])
async def rest_turn(session_id: int, file: UploadFile = File(...)) -> dict:
    """Ход одним запросом: загрузить файл целиком, получить ответ.

    Проще WebSocket, но без реалтайма: клиент сам решает, когда реплика
    закончилась, и ждёт полного ответа. Годится для мобильных клиентов
    с кнопкой «записать и отправить».
    """
    async with db() as session:
        conversation = await session.get(Conversation, session_id)
        if conversation is None:
            raise HTTPException(404, "Разговор не найден")

        raw = await file.read()
        if not raw:
            raise HTTPException(400, "Пустой файл")

        try:
            wav = await any_to_wav16k(raw)
        except AudioError as exc:
            raise HTTPException(400, str(exc)) from exc

        user_id = conversation.user_id
        try:
            transcript, report = await listen(wav)
            if not transcript.strip():
                raise HTTPException(422, "Речь не распознана — тишина или слишком тихо")
            result = await run_turn(session, conversation, transcript, report=report)
        except HTTPException:
            raise
        except Exception as exc:
            raise provider_error(exc) from exc

    # Вне сессии хода: REST отдаёт всё одним куском, поэтому разбор ждём
    await finalise_analysis(result, user_id, report)
    return turn_payload(result)


@app.post("/api/turn/{session_id}/text", tags=["разговор"])
async def rest_text_turn(session_id: int, payload: TextTurnRequest) -> dict:
    """Ход текстом. Произношение, естественно, не оценивается."""
    if not payload.text.strip():
        raise HTTPException(400, "Пустой текст")

    async with db() as session:
        conversation = await session.get(Conversation, session_id)
        if conversation is None:
            raise HTTPException(404, "Разговор не найден")
        user_id = conversation.user_id
        try:
            result = await run_turn(session, conversation, payload.text.strip())
        except HTTPException:
            raise
        except Exception as exc:
            raise provider_error(exc) from exc

    await finalise_analysis(result, user_id, None)
    return turn_payload(result)


@app.get("/api/stats/{user_id}", tags=["прогресс"])
async def stats(user_id: str) -> dict:
    async with db() as session:
        user = await get_user(session, user_id)
        return await mistake_stats(session, user)


@app.get("/api/mistakes/{user_id}", tags=["прогресс"])
async def mistakes(user_id: str, include_resolved: bool = False) -> list[dict]:
    async with db() as session:
        user = await get_user(session, user_id)
        query = select(Mistake).where(Mistake.user_id == user.id)
        if not include_resolved:
            query = query.where(Mistake.resolved_at.is_(None))
        result = await session.execute(query.order_by(Mistake.occurrences.desc()))
        return [
            {
                "kind": m.kind,
                "key": m.key,
                "example": m.example,
                "correction": m.correction,
                "explanation": m.explanation,
                "occurrences": m.occurrences,
                "resolved": m.resolved_at is not None,
                "first_seen": m.first_seen.isoformat(),
                "last_seen": m.last_seen.isoformat(),
            }
            for m in result.scalars()
        ]


@app.post("/api/realtime/token", tags=["разговор"])
async def realtime_token(payload: RealtimeRequest) -> dict:
    """Эфемерный ключ для OpenAI Realtime (speech-to-speech).

    Браузер соединяется с OpenAI напрямую по WebRTC, наш сервер только
    выдаёт короткоживущий токен — настоящий ключ в клиент не уезжает.

    В этом режиме произношение по фонемам НЕ оценивается: аудио до нас
    не доходит. Осознанный размен задержки на разбор.
    """
    if not settings.realtime_enabled or not settings.openai_api_key:
        raise HTTPException(400, "Быстрый режим выключен или нет OPENAI_API_KEY")

    async with db() as session:
        user = await get_user(session, payload.user_id or "anon")
        persona = await get_persona(session, payload.persona)
        instructions = build_system_prompt(
            persona, user, await active_mistakes(session, user)
        )
        voice = persona.tts_voice

    async with httpx.AsyncClient(timeout=20.0) as client:
        response = await client.post(
            "https://api.openai.com/v1/realtime/sessions",
            headers={
                "Authorization": f"Bearer {settings.openai_api_key}",
                "Content-Type": "application/json",
            },
            json={
                "model": settings.realtime_model,
                "voice": voice or settings.realtime_voice,
                "instructions": instructions,
                "modalities": ["audio", "text"],
                "input_audio_transcription": {"model": "whisper-1"},
            },
        )

    if response.status_code >= 400:
        log.error("Realtime token: %s", response.text[:300])
        raise HTTPException(502, "OpenAI не выдал сессию")

    return response.json()


# --- WebSocket ---------------------------------------------------------------


@app.websocket("/ws/{session_id}")
async def realtime_socket(websocket: WebSocket, session_id: int) -> None:
    """Реалтайм-разговор.

    Клиент шлёт поток PCM16 16 кГц моно; сервер сам определяет конец
    реплики (VAD) и отвечает событиями. Клиенту не нужно реализовывать
    ни VAD, ни перекодирование — только захват микрофона.
    """
    await websocket.accept()

    async with db() as session:
        conversation = await session.get(Conversation, session_id)
        if conversation is None:
            await websocket.send_json({"type": "error", "message": "Разговор не найден"})
            await websocket.close()
            return

    buffer = VoiceBuffer()
    busy = False   # пока обрабатываем реплику, новый звук не копим

    await websocket.send_json(
        {
            "type": "ready",
            "sample_rate": SAMPLE_RATE,
            "format": "pcm_s16le_mono",
            "vad": {
                "silence_ms": VAD_SILENCE_MS,
                "min_speech_ms": VAD_MIN_SPEECH_MS,
                "max_utterance_ms": MAX_UTTERANCE_MS,
            },
        }
    )

    async def process(wav: bytes) -> None:
        nonlocal busy
        busy = True
        try:
            await websocket.send_json({"type": "processing", "stage": "transcribing"})
            transcript, report = await listen(wav)

            if not transcript.strip():
                await websocket.send_json(
                    {"type": "error", "message": "Речь не распознана"}
                )
                return

            if report is not None:
                await websocket.send_json(
                    {"type": "pronunciation", **report.to_dict()}
                )

            await websocket.send_json({"type": "processing", "stage": "replying"})

            async with db() as session:
                conversation = await session.get(Conversation, session_id)
                user_id = conversation.user_id
                result = await run_turn(
                    session, conversation, transcript, report=report
                )

            # Реплика уходит немедленно — разбор ещё считается
            await websocket.send_json({"type": "reply", **turn_payload(result)["reply"]})

            # Догоняет через пару секунд, пока коуч уже говорит
            corrections = await finalise_analysis(result, user_id, report)
            if corrections:
                await websocket.send_json(
                    {"type": "corrections", "items": corrections}
                )

        except Exception as exc:  # noqa: BLE001
            log.exception("Реплика не обработана")
            await websocket.send_json({"type": "error", "message": str(exc)})
        finally:
            busy = False

    try:
        while True:
            payload = await websocket.receive_json()
            kind = payload.get("type")

            if kind == "audio":
                if busy:
                    continue     # коуч ещё отвечает — звук игнорируем
                try:
                    chunk = base64.b64decode(payload.get("data", ""), validate=True)
                except (binascii.Error, ValueError):
                    await websocket.send_json(
                        {"type": "error", "message": "Чанк не является корректным base64"}
                    )
                    continue
                if not chunk:
                    continue

                event = buffer.feed(chunk)
                if event == "speech_started":
                    await websocket.send_json({"type": "speech_started"})
                elif event == "speech_ended":
                    ms = round(buffer.duration_ms)
                    await websocket.send_json({"type": "speech_ended", "ms": ms})
                    await process(buffer.take_wav())

            elif kind == "commit":
                # Клиент сам решил, что реплика закончена
                if busy or not buffer.triggered:
                    continue
                await websocket.send_json(
                    {"type": "speech_ended", "ms": round(buffer.duration_ms)}
                )
                await process(buffer.take_wav())

            elif kind == "cancel":
                buffer.reset()
                await websocket.send_json({"type": "cancelled"})

            elif kind == "text":
                text = str(payload.get("text", "")).strip()
                if busy or not text:
                    continue
                busy = True
                try:
                    await websocket.send_json(
                        {"type": "processing", "stage": "replying"}
                    )
                    async with db() as session:
                        conversation = await session.get(Conversation, session_id)
                        user_id = conversation.user_id
                        result = await run_turn(session, conversation, text)

                    await websocket.send_json(
                        {"type": "reply", **turn_payload(result)["reply"]}
                    )
                    corrections = await finalise_analysis(result, user_id, None)
                    if corrections:
                        await websocket.send_json(
                            {"type": "corrections", "items": corrections}
                        )
                except Exception as exc:  # noqa: BLE001
                    log.exception("Текстовая реплика не обработана")
                    await websocket.send_json({"type": "error", "message": str(exc)})
                finally:
                    busy = False

            else:
                await websocket.send_json(
                    {"type": "error", "message": f"Неизвестный тип: {kind}"}
                )

    except WebSocketDisconnect:
        log.info("Клиент отключился от разговора %s", session_id)
    except Exception:
        log.exception("Ошибка в WebSocket %s", session_id)
        try:
            await websocket.send_json(
                {"type": "error", "message": "Внутренняя ошибка сервера"}
            )
        except Exception:
            pass


# =============================================================================

if __name__ == "__main__":
    import uvicorn

    print(f"\n  AI Coach API -> http://{settings.host}:{settings.port}")
    print(f"  Документация -> http://{settings.host}:{settings.port}/docs\n")
    # Передаём объект, а не строку "main:app": строка заставила бы uvicorn
    # импортировать модуль повторно, и вся инициализация выполнилась бы
    # дважды — второй engine к БД, потерянные записи о подмене .env.
    # Автоперезагрузка при этом недоступна, для неё есть uvicorn main:app --reload
    uvicorn.run(
        app,
        host=settings.host,
        port=settings.port,
        log_level=settings.log_level.lower(),
    )
