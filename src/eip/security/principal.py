"""The authenticated identity every request, agent and tool call carries."""

from __future__ import annotations

from enum import IntEnum

from pydantic import BaseModel, Field


class Clearance(IntEnum):
    PUBLIC = 0
    INTERNAL = 1
    CONFIDENTIAL = 2
    RESTRICTED = 3

    @classmethod
    def parse(cls, value: str | int) -> Clearance:
        if isinstance(value, int):
            return cls(value)
        return cls[value.upper()]


class Principal(BaseModel):
    user_id: str
    tenant_id: str
    roles: list[str] = Field(default_factory=list)
    department: str | None = None
    clearance: Clearance = Clearance.INTERNAL
    attributes: dict[str, str] = Field(default_factory=dict)

    def has_role(self, role: str) -> bool:
        return role in self.roles
