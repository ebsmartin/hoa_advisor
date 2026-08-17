"""Configuration loading.

Reads ``config.toml`` from the project root (falling back to
``config.example.toml``), and resolves the "auto" provider settings against
whichever API keys are actually present on this machine.
"""

from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

from . import secrets

PROJECT_ROOT = Path(__file__).resolve().parents[2]


@dataclass
class ChatConfig:
    provider: str = "auto"
    anthropic_model: str = "claude-opus-5"
    openai_model: str = "gpt-5"
    effort: str = "high"
    max_tokens: int = 8000

    @property
    def model(self) -> str:
        return self.anthropic_model if self.provider == "anthropic" else self.openai_model


@dataclass
class OcrConfig:
    provider: str = "auto"
    anthropic_model: str = "claude-opus-5"
    openai_model: str = "gpt-5"
    # OCR is transcription, not reasoning. Low effort is markedly faster and
    # cheaper per page with no measured loss of transcription accuracy.
    effort: str = "low"
    render_long_edge: int = 2200
    min_chars_per_page: int = 120

    @property
    def model(self) -> str:
        return self.anthropic_model if self.provider == "anthropic" else self.openai_model


@dataclass
class EmbeddingConfig:
    provider: str = "openai"
    model: str = "text-embedding-3-large"
    dim: int = 3072
    batch_size: int = 64


@dataclass
class ChunkingConfig:
    target_chars: int = 1400
    overlap_chars: int = 250


@dataclass
class RetrievalConfig:
    candidates: int = 60
    top_k: int = 18
    neighbor_window: int = 1
    query_expansion: bool = True


@dataclass
class ServerConfig:
    host: str = "127.0.0.1"
    port: int = 8077


@dataclass
class Config:
    docs_root: Path
    data_dir: Path
    chat: ChatConfig = field(default_factory=ChatConfig)
    ocr: OcrConfig = field(default_factory=OcrConfig)
    embeddings: EmbeddingConfig = field(default_factory=EmbeddingConfig)
    chunking: ChunkingConfig = field(default_factory=ChunkingConfig)
    retrieval: RetrievalConfig = field(default_factory=RetrievalConfig)
    server: ServerConfig = field(default_factory=ServerConfig)

    @property
    def db_path(self) -> Path:
        return self.data_dir / "hoa.db"

    @property
    def ocr_cache_dir(self) -> Path:
        return self.data_dir / "ocr_cache"


def _resolve_provider(requested: str) -> str:
    """Turn ``"auto"`` into a provider that actually has a usable key.

    Anthropic is preferred when a real API key is present; otherwise the app
    stays fully functional on OpenAI rather than failing at request time.
    """
    if requested in ("anthropic", "openai"):
        return requested
    if secrets.get_api_key("anthropic"):
        return "anthropic"
    return "openai"


def _config_path() -> Path | None:
    """Locate config.toml, or return None to fall back to defaults.

    PROJECT_ROOT is only meaningful for an editable install — once the package
    is installed normally (as in a container) it points into site-packages. So
    the working directory is searched first, and a missing file is not fatal:
    a deployment can be configured entirely through HOA_* environment
    variables.
    """
    explicit = os.environ.get("HOA_CONFIG")
    if explicit:
        return Path(explicit).expanduser()

    for base in (Path.cwd(), PROJECT_ROOT):
        for name in ("config.toml", "config.example.toml"):
            candidate = base / name
            if candidate.exists():
                return candidate
    return None


def load_config(path: Path | None = None) -> Config:
    """Load configuration, resolving relative paths against the project root."""
    cfg_path = path or _config_path()
    if cfg_path is None or not cfg_path.exists():
        raw: dict = {}
    else:
        with cfg_path.open("rb") as handle:
            raw = tomllib.load(handle)

    # Environment wins over the file, so one image can be pointed at whatever
    # paths the host provides without editing config.toml.
    docs_root = Path(os.environ.get("HOA_DOCS_ROOT") or raw.get("docs_root", "")).expanduser()
    data_dir = Path(os.environ.get("HOA_DATA_DIR") or raw.get("data_dir", "data")).expanduser()
    if not data_dir.is_absolute():
        # Relative to the config file when there is one, else the working
        # directory — never to site-packages.
        base = cfg_path.parent if cfg_path else Path.cwd()
        data_dir = base / data_dir

    chat = ChatConfig(**raw.get("chat", {}))
    chat.provider = _resolve_provider(chat.provider)

    ocr = OcrConfig(**raw.get("ocr", {}))
    ocr.provider = _resolve_provider(ocr.provider)

    return Config(
        docs_root=docs_root,
        data_dir=data_dir,
        chat=chat,
        ocr=ocr,
        embeddings=EmbeddingConfig(**raw.get("embeddings", {})),
        chunking=ChunkingConfig(**raw.get("chunking", {})),
        retrieval=RetrievalConfig(**raw.get("retrieval", {})),
        server=ServerConfig(**raw.get("server", {})),
    )
