"""Field-level encryption at rest for document and chunk text (Fernet / AES-128-CBC + HMAC).

In dev, when no key is configured, a key is derived from the JWT secret so the platform
runs out of the box; production refuses to start without ``EIP_ENCRYPTION_KEY``.
For KMS-backed envelope encryption, replace ``FieldCipher`` with a KMS data-key wrapper.
"""

from __future__ import annotations

import base64
import hashlib

from cryptography.fernet import Fernet, MultiFernet

from eip.config import Settings


class FieldCipher:
    def __init__(self, settings: Settings) -> None:
        if settings.encryption_key is not None:
            keys = [k.strip() for k in settings.encryption_key.get_secret_value().split(",")]
        else:
            digest = hashlib.sha256(
                b"eip-dev-key:" + settings.jwt_secret.get_secret_value().encode()
            ).digest()
            keys = [base64.urlsafe_b64encode(digest).decode()]
        # MultiFernet: first key encrypts, all keys decrypt -> supports key rotation.
        self._fernet = MultiFernet([_fernet(k) for k in keys])

    def encrypt(self, plaintext: str) -> str:
        return self._fernet.encrypt(plaintext.encode()).decode()

    def decrypt(self, token: str) -> str:
        return self._fernet.decrypt(token.encode()).decode()


def _fernet(key: str) -> Fernet:
    """A Fernet key as-is, or any other secret (e.g. a platform-generated random string)
    stretched to a valid key with SHA-256."""
    try:
        return Fernet(key.encode())
    except ValueError:
        return Fernet(base64.urlsafe_b64encode(hashlib.sha256(key.encode()).digest()))


def generate_key() -> str:
    return Fernet.generate_key().decode()
