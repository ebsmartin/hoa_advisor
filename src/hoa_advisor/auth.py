"""Password authentication for deployed instances.

The corpus is a private association's governing documents, meeting minutes,
insurance certificates, and owner correspondence. Once this app is reachable
from the internet, the login is the only thing between that and anyone who
guesses the URL — so the safe default is enforced in code:

* a password is configured  → authentication is on
* no password, bound to localhost → authentication is off (local use)
* no password, bound to anything else → **the server refuses to start**

That last rule is the important one. Exposing the app unauthenticated has to
be impossible by accident, not merely discouraged in a README.

Sessions are stateless signed cookies (HMAC-SHA256), and passwords are stored
as scrypt hashes. Both come from the standard library; there is no dependency
to keep patched.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import secrets as pysecrets
import time

SESSION_COOKIE = "hoa_session"
SESSION_MAX_AGE = 30 * 24 * 3600  # 30 days

_SCRYPT_N = 2**14
_SCRYPT_R = 8
_SCRYPT_P = 1
_SALT_BYTES = 16


class AuthError(RuntimeError):
    """Raised when the deployment is configured unsafely."""


# ------------------------------------------------------------------ passwords


def hash_password(password: str) -> str:
    """Return a ``scrypt$<salt>$<hash>`` string safe to put in an env var."""
    if not password:
        raise ValueError("password must not be empty")
    salt = pysecrets.token_bytes(_SALT_BYTES)
    derived = hashlib.scrypt(
        password.encode(), salt=salt, n=_SCRYPT_N, r=_SCRYPT_R, p=_SCRYPT_P, dklen=32
    )
    return f"scrypt${base64.b64encode(salt).decode()}${base64.b64encode(derived).decode()}"


def verify_password(password: str, stored: str) -> bool:
    """Constant-time check of ``password`` against a stored hash."""
    try:
        scheme, salt_b64, hash_b64 = stored.split("$", 2)
        if scheme != "scrypt":
            return False
        salt = base64.b64decode(salt_b64)
        expected = base64.b64decode(hash_b64)
    except (ValueError, TypeError):
        return False
    derived = hashlib.scrypt(
        password.encode(), salt=salt, n=_SCRYPT_N, r=_SCRYPT_R, p=_SCRYPT_P, dklen=32
    )
    return hmac.compare_digest(derived, expected)


# ------------------------------------------------------------------- sessions


def _sign(payload: bytes, secret: str) -> str:
    signature = hmac.new(secret.encode(), payload, hashlib.sha256).digest()
    return (
        base64.urlsafe_b64encode(payload).decode().rstrip("=")
        + "."
        + base64.urlsafe_b64encode(signature).decode().rstrip("=")
    )


def _unpad(value: str) -> bytes:
    return base64.urlsafe_b64decode(value + "=" * (-len(value) % 4))


def make_session(secret: str, *, max_age: int = SESSION_MAX_AGE) -> str:
    payload = json.dumps({"exp": int(time.time()) + max_age}).encode()
    return _sign(payload, secret)


def valid_session(token: str | None, secret: str) -> bool:
    if not token or "." not in token:
        return False
    encoded, signature = token.rsplit(".", 1)
    try:
        payload = _unpad(encoded)
        provided = _unpad(signature)
    except (ValueError, TypeError):
        return False
    expected = hmac.new(secret.encode(), payload, hashlib.sha256).digest()
    if not hmac.compare_digest(provided, expected):
        return False
    try:
        return json.loads(payload).get("exp", 0) > time.time()
    except (ValueError, TypeError):
        return False


# -------------------------------------------------------------- configuration


class AuthConfig:
    """Resolved authentication settings for one server process."""

    def __init__(self, password_hash: str | None, secret: str, enabled: bool):
        self.password_hash = password_hash
        self.secret = secret
        self.enabled = enabled

    def check(self, password: str) -> bool:
        return bool(self.password_hash) and verify_password(password, self.password_hash)


def _local_host(host: str) -> bool:
    return host in ("127.0.0.1", "localhost", "::1")


def resolve(host: str) -> AuthConfig:
    """Work out whether authentication is on, and refuse unsafe combinations.

    ``HOA_PASSWORD_HASH`` is preferred; ``HOA_PASSWORD`` is accepted for
    convenience and hashed at startup so a deployment can be stood up from a
    single environment variable.
    """
    stored = os.environ.get("HOA_PASSWORD_HASH", "").strip()
    plain = os.environ.get("HOA_PASSWORD", "").strip()

    if not stored and plain:
        stored = hash_password(plain)

    if not stored:
        if _local_host(host):
            return AuthConfig(None, "", enabled=False)
        raise AuthError(
            f"Refusing to serve on {host} without a password.\n\n"
            "This app exposes private HOA documents. Set a password before "
            "binding to a public interface:\n\n"
            "    export HOA_PASSWORD='some strong passphrase'\n\n"
            "or, preferred for deployment, store only the hash:\n\n"
            "    hoa set-password            # prints HOA_PASSWORD_HASH=...\n\n"
            "To run locally without a password, bind to 127.0.0.1 instead."
        )

    secret = os.environ.get("HOA_SESSION_SECRET", "").strip()
    if not secret:
        # Ephemeral secret: sessions simply do not survive a restart, which is
        # a mild annoyance rather than a security hole.
        secret = pysecrets.token_urlsafe(32)

    return AuthConfig(stored, secret, enabled=True)
