"""Common response for the finite Gaussian, quantization and stochastic operations."""

from pydantic import BaseModel, Field

from .models import Status
from .notation.models import InputDiagnostic


class FieldToolRow(BaseModel):
    label: str
    latex: str
    condition: str | None = None


class FieldToolCheck(BaseModel):
    name: str
    passed: bool


class FieldToolReport(BaseModel):
    status: Status
    message: str
    rows: list[FieldToolRow] = Field(default_factory=list)
    checks: list[str | FieldToolCheck] = Field(default_factory=list)
    conditions: list[str] = Field(default_factory=list)
    duration_ms: int = 0
    diagnostic: InputDiagnostic | None = None
