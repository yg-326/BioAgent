"""Owner-scoped MCP credentials from operator files; never store secrets in manifests."""

from __future__ import annotations

import asyncio
import json
import os
import re
from pathlib import Path

from pydantic import SecretStr

from resources import InvalidResource, UserContext


class FileCredentialProvider:
    def __init__(self, owners):
        try:
            if not isinstance(owners, dict):
                raise ValueError
            self._owners = {}
            for owner, entries in owners.items():
                if owner != "@system":
                    UserContext(user_id=owner)
                if not isinstance(entries, dict):
                    raise ValueError
                self._owners[owner] = {}
                for reference, values in entries.items():
                    if not isinstance(reference, str) or not 1 <= len(reference) <= 256 or not isinstance(values, dict):
                        raise ValueError
                    headers = {}
                    for key, value in values.items():
                        if (not isinstance(key, str) or not re.fullmatch(r"[!#$%&'*+.^_`|~0-9A-Za-z-]+", key)
                                or not isinstance(value, str) or any(ord(c) < 32 or ord(c) == 127 for c in value)):
                            raise ValueError
                        headers[key] = SecretStr(value)
                    self._owners[owner][reference] = headers
        except Exception:
            raise InvalidResource("Invalid owner-scoped MCP credential configuration") from None

    @classmethod
    def from_file(cls, path):
        try:
            with Path(path).open("rb") as stream:
                raw = stream.read(1024 * 1024 + 1)
            if len(raw) > 1024 * 1024:
                raise ValueError
            data = json.loads(raw)
            if not isinstance(data, dict) or set(data) != {"owners"}:
                raise ValueError
            return cls(data["owners"])
        except Exception:
            raise InvalidResource("MCP credential file is unavailable or invalid") from None

    async def __call__(self, owner_id, reference):
        values = self._owners.get(owner_id, {}).get(reference)
        if values is None:
            raise InvalidResource("MCP credential reference is unavailable for this owner")
        return {key: value.get_secret_value() for key, value in values.items()}


async def credential_provider(owner_id, reference):
    """Kernel hook reads only the scoped file mounted for its current execution."""
    path = os.environ.get("BIOAGENT_MCP_CREDENTIALS_FILE")
    if not path:
        raise InvalidResource("This execution has no configured MCP credential file")
    provider = await asyncio.to_thread(FileCredentialProvider.from_file, path)
    return await provider(owner_id, reference)
