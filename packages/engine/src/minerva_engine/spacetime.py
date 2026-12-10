"""Collinear Lorentz coordinates, inertial clock intervals and equal-time worldline slices."""

from __future__ import annotations

from typing import Annotated, Literal

import sympy as sp
from pydantic import BaseModel, ConfigDict, Field

from .errors import LimitError, MinervaMathError, diagnostic_of
from .field_report import FieldToolCheck, FieldToolReport, FieldToolRow
from .latexprint import to_latex
from .models import Limits, Status
from .textparse import parse_text

Scalar = Annotated[
    str, Field(min_length=1, max_length=100, description="Scalar in plain text syntax")
]
Name = Annotated[str, Field(pattern=r"^[A-Za-z][A-Za-z0-9_]{0,23}$")]
Sign = Literal[-1, 0, 1]
Reason = Literal[
    "invalid_setup", "invalid_speed", "undetermined_branch", "invalid_clock", "verification_failed"
]


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class EventPoint(StrictModel):
    t: Scalar
    x: Scalar


class Worldline(StrictModel):
    event: Name = Field(description="Name of the source event at which the two segments join")
    before_velocity: Scalar = Field(
        description="Signed source-frame velocity before the join, text syntax"
    )
    after_velocity: Scalar = Field(
        description="Signed source-frame velocity at and after the join, text syntax"
    )


class SimultaneousSlice(StrictModel):
    frame: Name = Field(
        description="Which frame supplies simultaneity: source, target or the exact declared frame label"
    )
    at_event: Name | None = Field(
        default=None,
        description="Use the time of this named event in the selected frame. Omit if after_all_joins is true.",
    )
    after_all_joins: bool = Field(
        default=False,
        description="Immediately after both worldlines' joins, in this slice's frame. The tool selects whichever join is later in that frame. Do not supply at_event as well.",
    )
    worldlines: tuple[Name, Name] = Field(
        description="Names of the two objects to measure simultaneously"
    )
    clock_readings: bool = Field(
        default=False,
        description="Also report the signed readings of ideal clocks at the intersections, zeroed at each worldline join",
    )


class EventComparison(StrictModel):
    events: tuple[Name, Name] = Field(
        description="Ordered pair; all differences mean second minus first"
    )
    inertial_clock: bool = Field(
        default=False,
        description="Ask for the elapsed time of an inertial clock joining these events, only for a timelike or coincident pair",
    )


class SpacetimeInput(StrictModel):
    source_frame: Name = Field(default="S", description="Label of the input frame")
    target_frame: Name = Field(
        default="Sp",
        description="Label of the frame moving at boost_velocity along +x in the source",
    )
    boost_velocity: Scalar = Field(
        description="Signed target velocity relative to source, in text syntax"
    )
    light_speed: Scalar = Field(
        default="c",
        description="Positive speed of light in the same units; default symbolic c. Pass 1 only for units with c=1.",
    )
    origin: Name = Field(description="Named event that becomes t'=x'=0")
    assumptions: dict[
        Name, Literal["real", "positive", "negative", "nonnegative", "nonpositive"]
    ] = Field(
        default_factory=dict,
        max_length=12,
        description='Declare every free symbol and any sign the user states, e.g. {"v": "positive", "L": "positive"}; c is already positive',
    )
    events: dict[Name, EventPoint] = Field(
        min_length=1,
        max_length=8,
        description="Named source-frame event coordinates t and x in text syntax",
    )
    worldlines: dict[Name, Worldline] = Field(
        default_factory=dict,
        max_length=8,
        description="Optional joined inertial segments; both source velocities must be supplied, equal for a single inertial line",
    )
    comparisons: list[EventComparison] = Field(default_factory=list, max_length=6)
    slices: list[SimultaneousSlice] = Field(default_factory=list, max_length=6)


class EventCoordinates(BaseModel):
    time_latex: str
    position_latex: str


class WorldlineReading(BaseModel):
    join_event: str
    before_velocity_latex: str
    after_velocity_latex: str


class SliceReading(BaseModel):
    frame: str
    at_event: str
    time_latex: str
    worldlines: tuple[str, str]
    positions_latex: tuple[str, str]
    velocities_latex: tuple[str, str]
    clock_offsets_latex: tuple[str, str] | None = None
    separation_latex: str
    common_rest: bool
    segments: tuple[Literal["before", "after"], Literal["before", "after"]]


class ComparisonReading(BaseModel):
    events: tuple[str, str]
    source_order: Sign | None
    target_order: Sign | None
    interval_squared_latex: str
    inertial_clock_latex: str | None = None


class SpacetimeReport(FieldToolReport):
    reason: Reason | None = None
    source_frame: str | None = None
    target_frame: str | None = None
    target_events: dict[str, EventCoordinates] = Field(default_factory=dict)
    worldlines: dict[str, WorldlineReading] = Field(default_factory=dict)
    comparisons: list[ComparisonReading] = Field(default_factory=list)
    slices: list[SliceReading] = Field(default_factory=list)


class Refusal(Exception):
    def __init__(self, status: Status, reason: Reason, explanation: str) -> None:
        self.status, self.reason, self.explanation = status, reason, explanation


def _invalid(message: str) -> Refusal:
    return Refusal(Status.PARSE_ERROR, "invalid_setup", message)


def _verified(left: sp.Expr, right: sp.Expr) -> None:
    if sp.simplify(left - right) != 0:
        raise Refusal(
            Status.NOT_VERIFIED,
            "verification_failed",
            "The independent symbolic checks did not confirm the requested result.",
        )


class _Calculation:
    def __init__(self, request: SpacetimeInput, limits: Limits) -> None:
        self.request, self.limits = request, limits
        if request.source_frame == request.target_frame or (
            request.source_frame == "target" or request.target_frame == "source"
        ):
            raise _invalid(
                "Frame labels must distinguish source from target and cannot reverse the reserved labels."
            )
        if request.origin not in request.events:
            raise _invalid("The origin must name one of the source events.")
        if request.assumptions.get("c", "positive") != "positive":
            raise _invalid("The reserved symbol c means a positive speed of light.")
        self.assumptions: dict[str, list[str]] = {
            name: [flag] for name, flag in {"c": "positive", **request.assumptions}.items()
        }
        self.restriction: dict[sp.Expr, sp.Expr] = {}
        self.c = self.read(request.light_speed)
        self.v = self.read(request.boost_velocity)
        if self.c.is_positive is not True:
            raise Refusal(
                Status.CONDITIONS_NOT_SATISFIED,
                "invalid_speed",
                "The speed of light must be known to be positive.",
            )
        # For a signed symbolic boost, reparameterize its physical domain for inequality checks only.
        multiplier, atom = self.v.as_coeff_Mul()
        if atom.is_Symbol and multiplier != 0 and not self.c.has(atom):
            flag = request.assumptions.get(str(atom), "real")
            r = sp.Dummy("rapidity_parameter", **{flag: True})
            self.restriction[atom] = self.c * r / (abs(multiplier) * sp.sqrt(1 + r**2))
        self.beta = self.v / self.c
        if self.sign(1 - self.beta**2) != 1:
            raise Refusal(
                Status.CONDITIONS_NOT_SATISFIED,
                "invalid_speed",
                "Require a subluminal boost. Supply a concrete speed or a signed symbolic speed with the corresponding physical domain.",
            )
        self.gamma = 1 / sp.sqrt(1 - self.beta**2)
        self.events = {
            name: (self.read(point.t), self.read(point.x)) for name, point in request.events.items()
        }
        self.t0, self.x0 = self.events[request.origin]
        self.target = {name: self.transform(*point) for name, point in self.events.items()}
        self.rows: list[FieldToolRow] = []

    def read(self, text: str) -> sp.Expr:
        denominators: list[sp.Expr] = []
        expr = parse_text(text, self.assumptions, self.limits, denominators=denominators)
        if any(str(s) not in self.assumptions for s in expr.free_symbols):
            raise _invalid("Declare every symbol in the input and state any known signs.")
        if expr.count_ops() > 16 or expr.has(sp.Function):
            raise _invalid("Use short algebraic scalar expressions in text syntax.")
        if any(self.sign(d) not in (-1, 1) for d in denominators):
            raise _invalid("A written denominator must be known to be nonzero.")
        bounded = sp.simplify(expr.xreplace(self.restriction))
        if bounded.is_real is not True or bounded.is_finite is not True:
            raise _invalid("A coordinate or speed must be real and finite on its stated domain.")
        return expr

    def sign(self, value: sp.Expr) -> Sign | None:
        known = sp.factor(value.xreplace(self.restriction))
        if known.is_zero is True:
            return 0
        if known.is_positive is True:
            return 1
        if known.is_negative is True:
            return -1
        return None

    def transform(self, t: sp.Expr, x: sp.Expr) -> tuple[sp.Expr, sp.Expr]:
        dt, dx = t - self.t0, x - self.x0
        tt = sp.simplify(self.gamma * (dt - self.v * dx / self.c**2))
        xx = sp.simplify(self.gamma * (dx - self.v * dt))
        # Inverse through the two null coordinates, whose Doppler factors are reciprocal.
        factor_plus = self.gamma * (1 + self.beta)
        factor_minus = self.gamma * (1 - self.beta)
        # Each factor is the inverse scaling in its own null coordinate.
        for before, after in (
            (self.c * dt + dx, factor_plus * (self.c * tt + xx)),
            (self.c * dt - dx, factor_minus * (self.c * tt - xx)),
        ):
            _verified(before, after)
        return tt, xx

    def comparison(self, comparison: EventComparison) -> ComparisonReading:
        a, b = comparison.events
        if a not in self.events or b not in self.events or a == b:
            raise _invalid("An event comparison needs two distinct named events.")
        t, x = (self.events[b][i] - self.events[a][i] for i in range(2))
        tt, xx = (self.target[b][i] - self.target[a][i] for i in range(2))
        interval = sp.factor((self.c * t - x) * (self.c * t + x))
        _verified(interval, self.c**2 * tt**2 - xx**2)
        source_order, target_order = self.sign(t), self.sign(tt)
        self.rows += [
            FieldToolRow(
                label=f"Time difference {b} minus {a} in {frame}",
                latex=to_latex(value),
                condition={
                    -1: f"{b} is earlier than {a}",
                    0: "Simultaneous",
                    1: f"{b} is later than {a}",
                    None: "Order is not fixed by the stated assumptions",
                }[sign],
            )
            for frame, value, sign in (
                (self.request.source_frame, t, source_order),
                (self.request.target_frame, tt, target_order),
            )
        ]
        self.rows.append(
            FieldToolRow(
                label=f"Spacetime interval squared for {a} and {b}",
                latex=to_latex(interval),
                condition="Convention: positive for timelike separation",
            )
        )
        clock = None
        if comparison.inertial_clock:
            if self.sign(interval) != 1 and not (self.sign(t) == self.sign(x) == 0):
                raise Refusal(
                    Status.CONDITIONS_NOT_SATISFIED,
                    "invalid_clock",
                    "An inertial clock needs a timelike pair or coincident coordinates; no elapsed clock time was inferred from a spacelike, null or undecided pair.",
                )
            clock = to_latex(sp.simplify(sp.sqrt(interval) / self.c))
            self.rows.append(
                FieldToolRow(
                    label=f"Elapsed inertial clock time for {a} and {b}",
                    latex=clock,
                    condition="Inertial clock joining these events",
                )
            )
        return ComparisonReading(
            events=comparison.events,
            source_order=source_order,
            target_order=target_order,
            interval_squared_latex=to_latex(interval),
            inertial_clock_latex=clock,
        )

    def slice(
        self, query: SimultaneousSlice, speeds: dict[str, tuple[sp.Expr, sp.Expr]]
    ) -> SliceReading:
        if query.frame in ("source", self.request.source_frame):
            target = False
        elif query.frame in ("target", self.request.target_frame):
            target = True
        else:
            raise _invalid(
                "Name source, target or one of the two declared frame labels for a slice."
            )
        coordinates = self.target if target else self.events
        frame = self.request.target_frame if target else self.request.source_frame
        if len(set(query.worldlines)) != 2 or any(name not in speeds for name in query.worldlines):
            raise _invalid(
                "A simultaneous slice needs two distinct worldline names. Declare both in worldlines with their source-frame velocities."
            )
        at_event = query.at_event
        if query.after_all_joins:
            if at_event is not None:
                raise _invalid(
                    "Choose either at_event or after_all_joins for a simultaneous slice."
                )
            first, second = (self.request.worldlines[name].event for name in query.worldlines)
            if first == second:
                at_event = first
            else:
                order = self.sign(coordinates[second][0] - coordinates[first][0])
                if order is None:
                    raise Refusal(
                        Status.CONDITIONS_NOT_SATISFIED,
                        "undetermined_branch",
                        f"Cannot determine the last join in {frame} from the stated signs.",
                    )
                at_event = second if order == 1 else first
        if at_event not in coordinates:
            raise _invalid("A simultaneous slice needs an existing at_event or after_all_joins.")
        time = coordinates[at_event][0]
        positions: list[sp.Expr] = []
        parts: list[Literal["before", "after"]] = []
        velocities: list[sp.Expr] = []
        clocks: list[str] = []
        for name in query.worldlines:
            join = self.request.worldlines[name].event
            tj, xj = self.events[join]
            delta = sp.simplify(time - coordinates[join][0])
            direction = self.sign(delta)
            if direction is None:
                raise Refusal(
                    Status.CONDITIONS_NOT_SATISFIED,
                    "undetermined_branch",
                    f"Cannot order slice {at_event} and join {join} in {frame}. Supply values or assumptions that select a worldline segment.",
                )
            before = direction == -1
            u = speeds[name][0 if before else 1]
            parts.append("before" if before else "after")
            lab_dt = (
                sp.simplify(delta / (self.gamma * (1 - self.v * u / self.c**2)))
                if target
                else delta
            )
            t, x = tj + lab_dt, xj + u * lab_dt
            if target:
                actual_t, actual_x = self.transform(t, x)
                speed = sp.simplify((u - self.v) / (1 - self.v * u / self.c**2))
                slope_t, slope_x = self.transform(tj + 1, xj + u)
                _verified(slope_x - coordinates[join][1], speed * (slope_t - coordinates[join][0]))
            else:
                actual_t, actual_x = t, x
                speed = u
            _verified(actual_t, time)
            _verified(actual_x, coordinates[join][1] + speed * delta)
            positions.append(actual_x)
            velocities.append(speed)
            if query.clock_readings:
                clock = sp.simplify(lab_dt * sp.sqrt(1 - u**2 / self.c**2))
                elapsed_x = actual_x - coordinates[join][1]
                _verified(clock**2, delta**2 - (elapsed_x / self.c) ** 2)
                if self.sign(clock) != direction:
                    raise Refusal(
                        Status.NOT_VERIFIED,
                        "verification_failed",
                        "Clock offset sign was not independently established.",
                    )
                clocks.append(to_latex(clock))
        x1, x2 = positions
        delta_x = sp.simplify(x2 - x1)
        sign = self.sign(delta_x)
        separation = sp.Abs(delta_x) if sign is None else sign * delta_x
        common_rest = all(self.sign(speed) == 0 for speed in velocities)
        u1, u2 = velocities
        a, b = query.worldlines
        label = f"Equal-time distance in {frame} at {at_event} between {a} and {b}"
        self.rows.append(
            FieldToolRow(
                label=label,
                latex=to_latex(separation),
                condition=f"{a}: {parts[0]} join; {b}: {parts[1]} join. "
                + (
                    "Common rest frame for these segments."
                    if common_rest
                    else "Common rest in this frame was not established."
                ),
            )
        )
        for name, position in zip(query.worldlines, positions, strict=True):
            self.rows.append(
                FieldToolRow(
                    label=f"Position of {name} in {frame} on the {at_event} slice",
                    latex=to_latex(position),
                )
            )
        self.rows.append(
            FieldToolRow(
                label=f"Velocities in {frame} on the {at_event} slice ({a}, {b})",
                latex=rf"\left({to_latex(u1)},\ {to_latex(u2)}\right)",
                condition="Velocities of the selected worldline segments",
            )
        )
        if clocks:
            for name, clock_latex in zip(query.worldlines, clocks, strict=True):
                self.rows.append(
                    FieldToolRow(
                        label=f"Clock on {name} on the {at_event} slice in {frame}",
                        latex=clock_latex,
                        condition="Signed ideal-clock reading, zero at its join event",
                    )
                )
        return SliceReading(
            frame=frame,
            at_event=at_event,
            time_latex=to_latex(time),
            worldlines=query.worldlines,
            positions_latex=(to_latex(x1), to_latex(x2)),
            velocities_latex=(to_latex(u1), to_latex(u2)),
            clock_offsets_latex=(clocks[0], clocks[1]) if clocks else None,
            separation_latex=to_latex(separation),
            common_rest=common_rest,
            segments=(parts[0], parts[1]),
        )

    def report(self) -> SpacetimeReport:
        req = self.request
        speeds: dict[str, tuple[sp.Expr, sp.Expr]] = {}
        for name, line in req.worldlines.items():
            if line.event not in self.events:
                raise _invalid("Each worldline join must name a source event.")
            before, after = self.read(line.before_velocity), self.read(line.after_velocity)
            if any(self.sign(self.c**2 - u**2) != 1 for u in (before, after)):
                raise Refusal(
                    Status.CONDITIONS_NOT_SATISFIED,
                    "invalid_speed",
                    "Both worldline segments must be timelike; their speeds must be known to be less than the speed of light.",
                )
            speeds[name] = before, after
        for name, (t, x) in self.target.items():
            self.rows.append(
                FieldToolRow(
                    label=f"Event {name} in {req.target_frame} (time, position)",
                    latex=rf"\left({to_latex(t)},\ {to_latex(x)}\right)",
                )
            )
        for name, (before, after) in speeds.items():
            self.rows.append(
                FieldToolRow(
                    label=f"Worldline {name} in {req.source_frame} (before velocity, after velocity)",
                    latex=rf"\left({to_latex(before)},\ {to_latex(after)}\right)",
                    condition=f"Joins at event {req.worldlines[name].event}",
                )
            )
        if len({pair.events for pair in req.comparisons}) != len(req.comparisons):
            raise _invalid("Supply each ordered event comparison only once.")
        comparisons = [self.comparison(pair) for pair in req.comparisons]
        slices = [self.slice(query, speeds) for query in req.slices]
        self.rows = list({row.label: row for row in self.rows}.values())
        conditions = [
            f"Collinear inertial frames with aligned axes. {req.target_frame} moves at {req.boost_velocity} relative to {req.source_frame}; light speed {req.light_speed}; require |{req.boost_velocity}| < {req.light_speed}.",
            f"The {req.origin} event sets the target origin. All event inputs and segment velocities refer to {req.source_frame}.",
        ]
        if req.assumptions:
            conditions.append(
                "Declared signs: "
                + ", ".join(f"{name} {flag}" for name, flag in req.assumptions.items())
                + "."
            )
        if slices:
            conditions.append(
                "Each frame fixes its simultaneity slices. A velocity change changes the worldline intersecting a slice. At a join use the segment immediately after the event. Common rest is decided by the selected velocities in the measuring frame."
            )
        checks = [
            FieldToolCheck(
                name="Event coordinates recovered by inverse transformation in null coordinates",
                passed=True,
            )
        ]
        if comparisons:
            checks.append(
                FieldToolCheck(name="Spacetime intervals agree in both frames", passed=True)
            )
        if slices:
            checks.append(
                FieldToolCheck(
                    name="Equal-time intersections agree with transformed segment slopes",
                    passed=True,
                )
            )
        if any(query.clock_readings for query in req.slices):
            checks.append(
                FieldToolCheck(
                    name="Signed clock offsets agree with the interval along each selected segment",
                    passed=True,
                )
            )
        return SpacetimeReport(
            status=Status.OK,
            message=f"Checked one-dimensional Lorentz calculation from {req.source_frame} to {req.target_frame}.",
            rows=self.rows,
            conditions=conditions,
            checks=checks,
            source_frame=req.source_frame,
            target_frame=req.target_frame,
            target_events={
                name: EventCoordinates(time_latex=to_latex(t), position_latex=to_latex(x))
                for name, (t, x) in self.target.items()
            },
            worldlines={
                name: WorldlineReading(
                    join_event=req.worldlines[name].event,
                    before_velocity_latex=to_latex(before),
                    after_velocity_latex=to_latex(after),
                )
                for name, (before, after) in speeds.items()
            },
            comparisons=comparisons,
            slices=slices,
        )


def spacetime_kinematics(request: SpacetimeInput, limits: Limits) -> SpacetimeReport:
    try:
        return _Calculation(request, limits).report()
    except Refusal as exc:
        return SpacetimeReport(status=exc.status, reason=exc.reason, message=exc.explanation)
    except LimitError as exc:
        return SpacetimeReport(status=Status.RESOURCE_LIMIT, message=str(exc))
    except MinervaMathError as exc:
        return SpacetimeReport(
            status=Status.PARSE_ERROR,
            reason="invalid_setup",
            message=str(exc),
            diagnostic=diagnostic_of(exc),
        )
