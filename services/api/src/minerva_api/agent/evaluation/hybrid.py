"""Replay a prompt-keyed hybrid selector in the evaluation harness only."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

from ..tools import TOOLS
from ..toolsets import group_of
from .discovery import Catalog
from .fusion import SIGNALS, signals


def digest(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


@dataclass(frozen=True)
class HybridPlan:
    choices: dict[str, str | None]
    fingerprint: str

    def augment(self, active: list[str], prompt: str) -> list[str]:
        name = self.choices[digest(prompt)]
        group = group_of(name) if name else None
        return [*active, group] if group and group not in active else active

    @classmethod
    def load(cls, path: Path, prompts: Iterable[str]) -> HybridPlan:
        """Recompute rankings from raw model observations. Never read an expected tool."""
        raw = path.read_text()
        data = json.loads(raw)
        index = Catalog(include_core=True)
        if data["catalog"] != digest(json.dumps(index.documents)):
            raise ValueError("hybrid catalog changed, regenerate the observations")
        config = json.loads(
            (
                Path(__file__).resolve().parents[6] / "docs/reliability/fusion-config.json"
            ).read_text()
        )
        if config["signals"] != list(SIGNALS):
            raise ValueError("hybrid configuration changed")
        choices: dict[str, str | None] = {}
        for prompt in dict.fromkeys(prompts):
            key = digest(prompt)
            if key not in data["rows"]:
                raise ValueError("missing hybrid observations for a prompt")
            vote, cosines = data["rows"][key]
            if vote != "none" and vote not in TOOLS:
                raise ValueError("unknown selector vote")
            combined = signals(index, prompt, cosines, vote).combine(config["weights"])
            choices[key] = combined.choose(*config["gate"])
        return cls(choices, digest(raw + json.dumps(config, sort_keys=True)))
