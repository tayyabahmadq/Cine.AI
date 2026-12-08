"""CineAI - story-first movie recommendation engine (pure Python, stdlib only)."""

from .engine import Engine, GENRES, MOODS  # noqa: F401
from . import chat  # noqa: F401

__all__ = ["Engine", "chat", "GENRES", "MOODS"]
