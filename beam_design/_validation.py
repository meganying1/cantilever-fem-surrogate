from math import isfinite


def require_positive(name: str, value: float) -> None:
    if not isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be finite and positive")


def require_position(x: float, length: float) -> None:
    if not 0 <= x <= length:
        raise ValueError(f"x must be between 0 and {length} meters, inclusive")
