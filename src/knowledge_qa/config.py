"""配置管理：从 .env 读取，提供全局 Settings 单例。"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

# 项目根目录（src/knowledge_qa/config.py 的上三级）
PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(PROJECT_ROOT / ".env")


def _int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, str(default)))
    except ValueError:
        return default


def _float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, str(default)))
    except ValueError:
        return default


def _flag(name: str, default: bool = True) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() not in ("", "0", "false", "no", "off")


@dataclass(frozen=True)
class Settings:
    """不可变配置对象，所有默认值都可通过 .env 覆盖。"""

    # DeepSeek
    deepseek_api_key: str = os.getenv("DEEPSEEK_API_KEY", "")
    deepseek_model: str = os.getenv("DEEPSEEK_MODEL", "deepseek-chat")
    deepseek_base_url: str = os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com")

    # Embedding
    embed_model_name: str = os.getenv("EMBED_MODEL_NAME", "BAAI/bge-small-zh-v1.5")

    # 检索
    similarity_top_k: int = _int("SIMILARITY_TOP_K", 6)
    similarity_threshold: float = _float("SIMILARITY_THRESHOLD", 0.30)
    chunk_size: int = _int("CHUNK_SIZE", 512)
    chunk_overlap: int = _int("CHUNK_OVERLAP", 64)

    # Agent
    max_retries: int = _int("MAX_RETRIES", 1)

    # 视频 / 音频转写
    asr_model_size: str = os.getenv("ASR_MODEL_SIZE", "small")
    asr_language: str = os.getenv("ASR_LANGUAGE", "zh") or None

    # 库外问题联网兜底
    web_fallback: bool = _flag("WEB_FALLBACK", True)
    web_search_top_k: int = _int("WEB_SEARCH_TOP_K", 3)
    web_search_timeout: float = _float("WEB_SEARCH_TIMEOUT", 8.0)
    web_fetch_pages: bool = _flag("WEB_FETCH_PAGES", True)

    # 路径
    data_dir: Path = PROJECT_ROOT / "data"
    raw_dir: Path = PROJECT_ROOT / "data" / "raw"
    storage_dir: Path = PROJECT_ROOT / "data" / "storage"

    def validate(self) -> None:
        """检查必要配置是否齐全。"""
        missing = []
        if not self.deepseek_api_key or self.deepseek_api_key.startswith("sk-your"):
            missing.append("DEEPSEEK_API_KEY")
        if missing:
            raise ValueError(
                f"缺少必要配置: {', '.join(missing)}。请复制 .env.example 为 .env 并填写。"
            )

    def ensure_dirs(self) -> None:
        """确保数据目录存在。"""
        self.raw_dir.mkdir(parents=True, exist_ok=True)
        self.storage_dir.mkdir(parents=True, exist_ok=True)


settings = Settings()
