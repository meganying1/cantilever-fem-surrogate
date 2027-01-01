from math import isfinite
from numbers import Integral
from typing import SupportsIndex


def require_finite(name: str, value: float) -> None:
    if not isfinite(value):
        raise ValueError(f"{name} must be finite")


def require_positive(name: str, value: float) -> None:
    if not isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be finite and positive")


def require_position(x: float, length: float) -> None:
    if not 0 <= x <= length:
        raise ValueError(f"x must be between 0 and {length} meters, inclusive")


def require_positive_integer(name: str, value: SupportsIndex) -> None:
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise TypeError(f"{name} must be an integer")
    if value <= 0:
        raise ValueError(f"{name} must be positive")
