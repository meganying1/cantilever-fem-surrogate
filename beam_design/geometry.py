"""Beam dimensions in meters and second moments of area in m⁴."""

from dataclasses import dataclass
from math import pi


@dataclass(frozen=True)
class Rectangle:
    width: float
    height: float

    @property
    def inertia(self) -> float:
        return self.width * self.height**3 / 12


@dataclass(frozen=True)
class Circle:
    diameter: float

    @property
    def inertia(self) -> float:
        return pi * self.diameter**4 / 64


CrossSection = Rectangle | Circle


@dataclass(frozen=True)
class Beam:
    length: float
    cross_section: CrossSection
