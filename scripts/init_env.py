"""Create a .env from .env.example with freshly generated secrets (never overwrites)."""

import secrets
import sys
from pathlib import Path

from cryptography.fernet import Fernet

root = Path(__file__).resolve().parents[1]
env, example = root / ".env", root / ".env.example"
if env.exists():
    sys.exit(".env already exists; not overwriting.")
text = example.read_text()
text = text.replace("EIP_JWT_SECRET=\n", f"EIP_JWT_SECRET={secrets.token_urlsafe(48)}\n")
text = text.replace("EIP_ENCRYPTION_KEY=\n", f"EIP_ENCRYPTION_KEY={Fernet.generate_key().decode()}\n")
env.write_text(text)
print(f"Wrote {env}. Add your ANTHROPIC_API_KEY to it.")
