"""Data shapes shared by the agents, the API and the evals."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

Status = Literal["compliant", "partial", "non_compliant", "unknown"]
Severity = Literal["low", "medium", "high"]


class SecurityFinding(BaseModel):
    kind: str
    detail: str
    excerpt: str


class Requirement(BaseModel):
    id: str
    clause: str = ""
    text: str
    category: str = "general"
    mandatory: bool = True


class Chunk(BaseModel):
    id: str  # "<doc_slug>#c<n>"
    doc: str
    title: str = ""
    text: str
    score: float = 0.0


class MatrixRow(BaseModel):
    requirement_id: str
    clause: str = ""
    requirement: str
    status: Status
    justification: str
    citations: list[str] = Field(default_factory=list)


class Risk(BaseModel):
    title: str
    severity: Severity
    detail: str
    requirement_id: str | None = None
    mitigation: str = ""


class Critique(BaseModel):
    unsupported: list[str] = Field(default_factory=list)  # sentences lacking valid support
    notes: str = ""
    approved: bool = False
