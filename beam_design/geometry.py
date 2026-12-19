"""Beam dimensions in meters and second moments of area in m⁴."""

from dataclasses import dataclass
from math import pi

from ._validation import require_positive


@dataclass(frozen=True)
class Rectangle:
    width: float
    height: float

    def __post_init__(self) -> None:
        require_positive("width", self.width)
        require_positive("height", self.height)

    @property
    def inertia(self) -> float:
        return self.width * self.height**3 / 12


@dataclass(frozen=True)
class Circle:
    diameter: float

    def __post_init__(self) -> None:
        require_positive("diameter", self.diameter)

    @property
    def height(self) -> float:
        return self.diameter

    @property
    def inertia(self) -> float:
        return pi * self.diameter**4 / 64


@dataclass(frozen=True)
class HollowCircle:
    outer_diameter: float
    inner_diameter: float

    def __post_init__(self) -> None:
        require_positive("outer_diameter", self.outer_diameter)
        require_positive("inner_diameter", self.inner_diameter)
        if self.inner_diameter >= self.outer_diameter:
            raise ValueError("inner_diameter must be smaller than outer_diameter")

    @property
    def height(self) -> float:
        return self.outer_diameter

    @property
    def inertia(self) -> float:
        return pi * (self.outer_diameter**4 - self.inner_diameter**4) / 64


CrossSection = Rectangle | Circle | HollowCircle


@dataclass(frozen=True)
class Beam:
    length: float
    cross_section: CrossSection

    def __post_init__(self) -> None:
        require_positive("length", self.length)
        if not isinstance(self.cross_section, CrossSection):
            raise TypeError(
                "cross_section must be a Rectangle, Circle, or HollowCircle"
            )
