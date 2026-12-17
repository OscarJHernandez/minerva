"""Truncated Taylor series (jets) with numpy array coefficients: exact forward-mode derivatives of a lambdified
expression with respect to one parameter, evaluated on a whole quadrature grid at once (no finite differences)."""

from __future__ import annotations

from typing import Any

import numpy as np

ORDER = 3


class Jet:
    """f(s0 + d) = c[0] + c[1] d + ... + c[ORDER] d^ORDER (coefficients, not derivatives)."""

    __array_priority__ = 1000

    def __init__(self, coeffs: list[Any]) -> None:
        self.c = [np.asarray(x, dtype=float) for x in coeffs]

    @staticmethod
    def const(x: Any) -> Jet:
        return Jet([x] + [0.0] * ORDER)

    @staticmethod
    def lift(x: Any) -> Jet:
        return x if isinstance(x, Jet) else Jet.const(x)

    def __add__(self, o: Any) -> Jet:
        o = Jet.lift(o)
        return Jet([a + b for a, b in zip(self.c, o.c, strict=True)])

    __radd__ = __add__

    def __neg__(self) -> Jet:
        return Jet([-a for a in self.c])

    def __sub__(self, o: Any) -> Jet:
        return self + (-Jet.lift(o))

    def __rsub__(self, o: Any) -> Jet:
        return Jet.lift(o) - self

    def __mul__(self, o: Any) -> Jet:
        if not isinstance(o, Jet):
            return Jet([a * o for a in self.c])
        out = [np.zeros(np.broadcast(self.c[0], o.c[0]).shape) for _ in range(ORDER + 1)]
        for i in range(ORDER + 1):
            for j in range(ORDER + 1 - i):
                out[i + j] = out[i + j] + self.c[i] * o.c[j]
        return Jet(out)

    __rmul__ = __mul__

    def recip(self) -> Jet:
        a0 = self.c[0]
        out = [1.0 / a0]
        for n in range(1, ORDER + 1):
            s = sum(self.c[k] * out[n - k] for k in range(1, n + 1))
            out.append(-s / a0)
        return Jet(out)

    def __truediv__(self, o: Any) -> Jet:
        return self * (Jet.lift(o).recip())

    def __rtruediv__(self, o: Any) -> Jet:
        return Jet.lift(o) * self.recip()

    def __pow__(self, p: Any) -> Jet:
        if isinstance(p, int | np.integer) or (isinstance(p, float) and p.is_integer()):
            n = int(p)
            if n < 0:
                return (self ** (-n)).recip()
            out = Jet.const(np.ones_like(self.c[0]))
            base = self
            while n:
                if n & 1:
                    out = out * base
                base = base * base
                n >>= 1
            return out
        if float(p) == 0.5:
            return jsqrt(self)  # type: ignore[no-any-return]
        if float(p) == -0.5:
            return jsqrt(self).recip()  # type: ignore[no-any-return]
        if float(p) == 1.5:
            return jsqrt(self) * self  # type: ignore[no-any-return]
        if float(p) == -1.5:
            return (jsqrt(self) * self).recip()  # type: ignore[no-any-return]
        raise ValueError("unsupported power in a jet")

    def derivative(self, k: int) -> Any:
        fact = 1
        for i in range(2, k + 1):
            fact *= i
        return self.c[k] * fact


def jsqrt(x: Any) -> Any:
    if not isinstance(x, Jet):
        return np.sqrt(x)
    a0 = np.sqrt(x.c[0])
    out = [a0]
    for n in range(1, ORDER + 1):
        s = x.c[n] - sum(out[k] * out[n - k] for k in range(1, n))
        out.append(s / (2 * a0))
    return Jet(out)


def jlog(x: Any) -> Any:
    if not isinstance(x, Jet):
        return np.log(x)
    inv = x.recip()
    d = Jet([x.c[k] * k for k in range(1, ORDER + 1)] + [0.0])  # x'(d) coefficients shifted
    prod = d * inv
    out = [np.log(x.c[0])] + [prod.c[n - 1] / n for n in range(1, ORDER + 1)]
    return Jet(out)


MODULE = {"sqrt": jsqrt, "log": jlog}
