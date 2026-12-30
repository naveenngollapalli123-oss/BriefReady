"""Environment configuration for BriefReady.

API keys are loaded strictly on the backend from environment variables
or a local `.env` file. They are never sent to the frontend.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ENV_FILE_PATH = PROJECT_ROOT / ".env"

PLACEHOLDER_KEY_MARKERS = (
    "your_gemini_api_key",
    "your_api_key",
    "replace_me",
    "paste_your_key",
    "changeme",
)


@dataclass(frozen=True)
class Settings:
    app_name: str = "BriefReady"
    app_tagline: str = "Clarity Before Commitment."
    gemini_api_key: str = ""
    gemini_model: str = "gemini-3.5-flash-lite"
    gemini_max_attempts: int = 3
    gemini_retry_base_delay: float = 1.0
    gemini_retry_max_delay: float = 8.0
    gemini_retry_jitter: float = 0.5
    gemini_max_rate_limit_wait: float = 15.0
    max_request_chars: int = 20_000
    min_meaningful_words: int = 12


def get_settings() -> Settings:
    """Read current environment settings (reloading `.env` if updated)."""
    load_dotenv(dotenv_path=ENV_FILE_PATH, override=False)

    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    model = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite").strip() or "gemini-3.5-flash-lite"

    return Settings(
        gemini_api_key=api_key,
        gemini_model=model,
    )


def is_api_key_configured(settings: Settings | None = None) -> bool:
    """Return True only when a non-placeholder GEMINI_API_KEY is present."""
    current = settings or get_settings()
    key = current.gemini_api_key.strip()
    if not key:
        return False

    lowered = key.lower()
    if any(marker in lowered for marker in PLACEHOLDER_KEY_MARKERS):
        return False

    # Sanity length check without restricting exact key prefix format.
    return len(key) >= 16


def get_setup_steps() -> list[str]:
    """Return beginner-friendly backend setup instructions without exposing secrets."""
    return [
        "Copy the `.env.example` file in the BriefReady folder and rename the copy to `.env`.",
        "Open `.env` in a text editor and paste your real key into `GEMINI_API_KEY=...`.",
        "Save the file and restart the BriefReady server (`uvicorn backend.main:app --reload`).",
    ]
