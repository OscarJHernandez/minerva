#!/usr/bin/env python3
"""Automated tutoring QA: simulated students (a cheap Claude model) ask Minerva for help with problems from
Apollo Lyceum, sessions are judged and scored, and each run is added to a history. See `docs/tutor-qa.md`.

    uv run python scripts/tutor_qa.py run --help
    uv run python scripts/tutor_qa.py trend
"""

from __future__ import annotations

import sys

from minerva_api.tutorqa.cli import main

if __name__ == "__main__":
    sys.exit(main())
