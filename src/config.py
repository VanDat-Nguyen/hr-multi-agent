"""
Centralized configuration loader for TalentFlow AI.
Loads `.env` from the project root using `python-dotenv`, normalizes OpenAI-compatible
API endpoints (OpenRouter, HuggingFace Router, Groq, Ollama/Cloudflare Tunnel),
and logs connection health checks into `logs/app.log`.
"""

from dataclasses import dataclass
import os
from pathlib import Path
from typing import Tuple

import requests

from src.logger import get_logger

try:
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover
    def load_dotenv(*_args, **_kwargs) -> bool:
        return False


PROJECT_ROOT = Path(__file__).resolve().parents[1]
ENV_FILE = PROJECT_ROOT / ".env"

DEFAULT_QWEN_API_BASE = "https://openrouter.ai/api/v1/chat/completions"
DEFAULT_QWEN_MODEL = "qwen/qwen-2.5-72b-instruct"
DEFAULT_OPENROUTER_SORT = "latency"
DEFAULT_MONGODB_DB = "hr_automation_crewai"

logger = get_logger("Config")


def load_project_env(override: bool = False) -> bool:
    """Loads `.env` from the project root if present."""
    if ENV_FILE.exists():
        return bool(load_dotenv(dotenv_path=ENV_FILE, override=override))
    return False


def normalize_chat_completions_url(raw_url: str) -> str:
    """
    Normalizes an OpenAI-compatible base URL into a full `/chat/completions` endpoint.
    """
    url = (raw_url or "").strip().rstrip("/")
    if not url:
        return DEFAULT_QWEN_API_BASE
    if url.endswith("/chat/completions"):
        return url
    if url.endswith("/v1") or url.endswith("/api/v1"):
        return f"{url}/chat/completions"
    if "/v1/" in url:
        return url
    return f"{url}/v1/chat/completions"


@dataclass
class AppSettings:
    qwen_api_base: str
    qwen_api_key: str
    qwen_model: str
    qwen_timeout: int
    openrouter_provider_sort: str
    mongodb_uri: str
    mongodb_db_name: str
    env_file_exists: bool

    @property
    def has_live_llm_config(self) -> bool:
        return bool(self.qwen_api_base and self.qwen_api_key)


def get_settings(reload_env: bool = False) -> AppSettings:
    load_project_env(override=reload_env)

    raw_base = (
        os.getenv("QWEN_API_BASE")
        or os.getenv("LLM_BASE_URL")
        or os.getenv("OPENAI_API_BASE")
        or DEFAULT_QWEN_API_BASE
    )
    api_key = (
        os.getenv("QWEN_API_KEY")
        or os.getenv("LLM_API_KEY")
        or os.getenv("OPENAI_API_KEY")
        or ""
    ).strip()
    model = (
        os.getenv("QWEN_MODEL")
        or os.getenv("LLM_MODEL")
        or DEFAULT_QWEN_MODEL
    ).strip()

    try:
        timeout = int(os.getenv("QWEN_API_TIMEOUT", "45"))
    except ValueError:
        timeout = 45

    provider_sort = (os.getenv("OPENROUTER_PROVIDER_SORT") or DEFAULT_OPENROUTER_SORT).strip().lower()
    if provider_sort not in ("latency", "throughput", "default"):
        provider_sort = DEFAULT_OPENROUTER_SORT

    mongo_uri = (
        os.getenv("MONGODB_URI")
        or os.getenv("MONGO_URI")
        or ""
    ).strip()
    mongo_db = (os.getenv("MONGODB_DB_NAME") or DEFAULT_MONGODB_DB).strip()

    return AppSettings(
        qwen_api_base=normalize_chat_completions_url(raw_base),
        qwen_api_key=api_key,
        qwen_model=model,
        qwen_timeout=max(10, timeout),
        openrouter_provider_sort=provider_sort,
        mongodb_uri=mongo_uri,
        mongodb_db_name=mongo_db,
        env_file_exists=ENV_FILE.exists(),
    )


def test_llm_connection(
    api_base: str,
    api_key: str,
    model_name: str,
    timeout: int = 25,
) -> Tuple[bool, str]:
    """
    Sends a minimal 1-turn ping to verify that the remote OpenAI-compatible endpoint
    (OpenRouter / HuggingFace / Colab Ollama Cloudflare Tunnel) is reachable and responding.
    """
    endpoint = normalize_chat_completions_url(api_base)
    if not api_key or not api_key.strip():
        msg = "Thiếu QWEN_API_KEY (điền API key OpenRouter/HF hoặc 'ollama' nếu dùng Ollama)."
        logger.warning("LLM ping skipped: %s", msg)
        return False, msg

    headers = {
        "Authorization": f"Bearer {api_key.strip()}",
        "Content-Type": "application/json",
    }
    if "openrouter.ai" in endpoint.lower():
        headers["HTTP-Referer"] = "http://localhost:8501"
        headers["X-Title"] = "TalentFlow AI HR Automation"

    payload = {
        "model": model_name,
        "messages": [
            {"role": "system", "content": "Reply with OK only."},
            {"role": "user", "content": "Ping"},
        ],
        "temperature": 0.0,
        "max_tokens": 16,
    }
    logger.info("Testing LLM connection -> endpoint=%s | model=%s", endpoint, model_name)
    try:
        resp = requests.post(endpoint, headers=headers, json=payload, timeout=timeout)
        if resp.status_code == 200:
            data = resp.json()
            reply = (
                data.get("choices", [{}])[0]
                .get("message", {})
                .get("content", "")
                .strip()
            )
            msg = f"Kết nối thành công tới `{model_name}` — Phản hồi: `{reply[:60]}`"
            logger.info("LLM ping SUCCESS -> model=%s | reply=%s", model_name, reply[:60])
            return True, msg

        err_preview = resp.text[:400].replace("\n", " ")
        msg = f"HTTP {resp.status_code} từ `{endpoint}`: {err_preview}"
        logger.error("LLM ping FAILED -> status=%s | body=%s", resp.status_code, err_preview)
        return False, msg
    except requests.exceptions.Timeout:
        msg = f"Hết thời gian chờ ({timeout}s) khi gọi `{endpoint}`."
        logger.error("LLM ping TIMEOUT -> %s", msg)
        return False, msg
    except Exception as exc:
        msg = f"Lỗi kết nối tới `{endpoint}`: {exc}"
        logger.exception("LLM ping EXCEPTION -> %s", msg)
        return False, msg
