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


CrossSection = Rectangle | Circle


@dataclass(frozen=True)
class Beam:
    length: float
    cross_section: CrossSection

    def __post_init__(self) -> None:
        require_positive("length", self.length)
        if not isinstance(self.cross_section, CrossSection):
            raise TypeError("cross_section must be a Rectangle or Circle")
