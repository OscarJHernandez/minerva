"""The `complex_plane` operation: a picture of f over the user's window, a contour, a contour integral, a residue."""

from __future__ import annotations

from ..errors import LimitError, MinervaMathError, UnsupportedInput
from ..models import Limits, Status
from .core import Refusal
from .integrate import contour_action, integrate_action
from .laurent import laurent_action
from .models import ComplexPlaneInput, ComplexPlaneResult
from .picture import picture
from .residues import residue_action
from .value import value_action


def complex_plane(data: ComplexPlaneInput, limits: Limits) -> ComplexPlaneResult:
    try:
        if data.action == "picture":
            return picture(data, limits)
        if data.action == "contour":
            return contour_action(data, limits)
        if data.action == "integrate":
            return integrate_action(data, limits)
        if data.action == "laurent":
            return laurent_action(data, limits)
        if data.action == "value":
            return value_action(data, limits)
        return residue_action(data, limits)
    except Refusal as exc:
        return ComplexPlaneResult(
            status=exc.status, reason=exc.reason, message=str(exc), action=data.action
        )
    except LimitError as exc:
        return ComplexPlaneResult(
            status=Status.RESOURCE_LIMIT,
            reason="resource_limit",
            message=str(exc),
            action=data.action,
        )
    except UnsupportedInput as exc:
        return ComplexPlaneResult(
            status=Status.UNSUPPORTED, reason="parse_error", message=str(exc), action=data.action
        )
    except MinervaMathError as exc:
        return ComplexPlaneResult(
            status=Status.PARSE_ERROR, reason="parse_error", message=str(exc), action=data.action
        )
