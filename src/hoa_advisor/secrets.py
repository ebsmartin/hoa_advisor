"""API key resolution.

Keys are never stored in this repo. Each provider is resolved from, in order:

1. ``HOA_<PROVIDER>_API_KEY``            — the key itself, in the environment
2. ``HOA_<PROVIDER>_API_KEY_FILE``       — path to a file containing the key
3. the provider's own conventional env var (``OPENAI_API_KEY`` etc.)
4. a short list of known key-file locations on this machine

The file form is the one that actually works on WSL: there is no Secret
Service, so ``keyring`` silently stores and returns nothing, and putting a key
in the environment leaks it into shell history and every child process.
"""

from __future__ import annotations

import os
import re
from pathlib import Path


def _secrets_dirs() -> list[Path]:
    """Candidate key-file directories, discovered rather than hardcoded.

    On WSL the natural place to keep keys is the Windows side, where they are
    outside every project tree. The username is resolved at runtime so this
    works on any machine.
    """
    override = os.environ.get("HOA_SECRETS_DIR")
    if override:
        return [Path(override).expanduser()]

    dirs = [Path.home() / ".secrets"]
    windows_users = Path("/mnt/c/Users")
    if windows_users.is_dir():
        for name in (os.environ.get("USER"), os.environ.get("USERNAME")):
            if name and (windows_users / name).is_dir():
                dirs.append(windows_users / name / "Desktop" / "Projects" / "secrets")
    return dirs

_KEY_PATTERNS = {
    # Real Anthropic API keys start sk-ant-api. An sk-ant-oat token is a Claude
    # Code OAuth token: it is short-lived and is rejected by the Messages API
    # when sent as x-api-key, so it is deliberately not matched here.
    "anthropic": re.compile(r"\bsk-ant-api[A-Za-z0-9_\-]{20,}"),
    "openai": re.compile(r"\bsk-[A-Za-z0-9_\-]{20,}"),
}

_FALLBACK_ENV = {
    "anthropic": "ANTHROPIC_API_KEY",
    "openai": "OPENAI_API_KEY",
}

# Filenames looked for inside each candidate directory, in order.
_FALLBACK_NAMES: dict[str, list[str]] = {
    "anthropic": [
        "hoa_advisor/ANTHROPIC_API_KEY.txt",
        "ANTHROPIC_API_KEY.txt",
    ],
    "openai": [
        "hoa_advisor/OPENAI_API_KEY.txt",
        "OPENAI_API_KEY.txt",
        "DirectoryDaemon/OpenAI_API_KEY.txt",
    ],
}


def _fallback_files(provider: str) -> list[Path]:
    return [
        directory / name
        for directory in _secrets_dirs()
        for name in _FALLBACK_NAMES.get(provider, [])
    ]


def _extract(text: str, provider: str) -> str | None:
    """Pull the first credential-looking token out of a key file.

    Tolerates a label line, a trailing newline, or a BOM — all common when the
    file was written on the Windows side.
    """
    pattern = _KEY_PATTERNS.get(provider)
    if pattern:
        match = pattern.search(text)
        if match:
            return match.group(0)
    stripped = text.strip()
    # Single-line file with no recognizable prefix.
    if stripped and "\n" not in stripped and len(stripped) > 20:
        return stripped
    return None


def _read_key_file(path: Path, provider: str) -> str | None:
    try:
        raw = path.expanduser().read_text(encoding="utf-8-sig", errors="replace")
    except OSError:
        return None
    return _extract(raw, provider)


def get_api_key(provider: str) -> str | None:
    """Resolve the API key for ``provider`` ("anthropic" or "openai")."""
    provider = provider.lower()
    upper = provider.upper()

    direct = os.environ.get(f"HOA_{upper}_API_KEY")
    if direct:
        return direct.strip()

    key_file = os.environ.get(f"HOA_{upper}_API_KEY_FILE")
    if key_file:
        found = _read_key_file(Path(key_file), provider)
        if found:
            return found

    env_var = _FALLBACK_ENV.get(provider)
    if env_var:
        value = os.environ.get(env_var)
        if value:
            return value.strip()

    # DirectoryDaemon on this machine points at its key via a *_FILE env var.
    legacy_file = os.environ.get(f"ADVISORFS_{upper}_API_KEY_FILE")
    if legacy_file:
        found = _read_key_file(Path(legacy_file), provider)
        if found:
            return found

    for candidate in _fallback_files(provider):
        found = _read_key_file(candidate, provider)
        if found:
            return found

    return None


def key_status(provider: str) -> tuple[bool, str]:
    """Return ``(available, human-readable explanation)`` for ``provider``."""
    key = get_api_key(provider)
    if key:
        return True, f"{provider}: key found ({key[:11]}…)"
    if provider == "anthropic":
        candidates = _fallback_files("anthropic")
        where = str(candidates[0]) if candidates else "~/.secrets/ANTHROPIC_API_KEY.txt"
        return False, (
            "anthropic: no API key found. A Claude Code OAuth token "
            "(sk-ant-oat…) is not an API key and will not work here. Get an "
            f"API key from console.anthropic.com and save it to {where}"
        )
    return False, f"{provider}: no API key found"
