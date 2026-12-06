"""Exact numbers from the user's numbers (operation `numeric`): evaluation at given values and small data summaries,
each confirmed by an independent second implementation."""

from .compute import numeric, read_number
from .models import Counts, NumericInput, NumericResult, NumericValue

__all__ = ["Counts", "NumericInput", "NumericResult", "NumericValue", "numeric", "read_number"]
