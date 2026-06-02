import json
from typing import Optional

class MockRedis:
    """A simple in-memory mock for Redis for local development without a Redis server."""
    def __init__(self):
        self.data = {}

    async def get(self, key: str) -> Optional[str]:
        return self.data.get(key)

    async def set(self, key: str, value: str, ex: Optional[int] = None) -> bool:
        self.data[key] = value
        return True

    async def delete(self, key: str) -> int:
        if key in self.data:
            del self.data[key]
            return 1
        return 0

    async def ping(self) -> bool:
        return True
