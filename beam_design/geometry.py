"""Beam dimensions in meters and second moments of area in m⁴."""

from dataclasses import dataclass
from math import pi

from ._validation import require_positive


class _SymmetricSection:
    """Symmetric about the bending axis, so the neutral axis is at mid-height."""

    @property
    def top_fiber_distance(self) -> float:
        return self.height / 2


@dataclass(frozen=True)
class Rectangle(_SymmetricSection):
    width: float
    height: float

    def __post_init__(self) -> None:
        require_positive("width", self.width)
        require_positive("height", self.height)

    @property
    def inertia(self) -> float:
        return self.width * self.height**3 / 12


@dataclass(frozen=True)
class Circle(_SymmetricSection):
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
class HollowCircle(_SymmetricSection):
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


@dataclass(frozen=True)
class HollowRectangle(_SymmetricSection):
    """Rectangular tube with a uniform wall thickness."""

    width: float
    height: float
    wall_thickness: float

    def __post_init__(self) -> None:
        require_positive("width", self.width)
        require_positive("height", self.height)
        require_positive("wall_thickness", self.wall_thickness)
        if 2 * self.wall_thickness >= min(self.width, self.height):
            raise ValueError(
                "wall_thickness must be less than half the width and height"
            )

    @property
    def inertia(self) -> float:
        inner_width = self.width - 2 * self.wall_thickness
        inner_height = self.height - 2 * self.wall_thickness
        return (self.width * self.height**3 - inner_width * inner_height**3) / 12


@dataclass(frozen=True)
class IBeam(_SymmetricSection):
    """Symmetric I-section bending about the axis parallel to the flanges."""

    flange_width: float
    height: float
    flange_thickness: float
    web_thickness: float

    def __post_init__(self) -> None:
        require_positive("flange_width", self.flange_width)
        require_positive("height", self.height)
        require_positive("flange_thickness", self.flange_thickness)
        require_positive("web_thickness", self.web_thickness)
        if 2 * self.flange_thickness >= self.height:
            raise ValueError("flange_thickness must be less than half the height")
        if self.web_thickness >= self.flange_width:
            raise ValueError("web_thickness must be smaller than flange_width")

    @property
    def inertia(self) -> float:
        web_height = self.height - 2 * self.flange_thickness
        gap_width = self.flange_width - self.web_thickness
        return (self.flange_width * self.height**3 - gap_width * web_height**3) / 12


@dataclass(frozen=True)
class TSection:
    """T-section with the flange on top, bending about the axis parallel to it."""

    flange_width: float
    height: float
    flange_thickness: float
    web_thickness: float

    def __post_init__(self) -> None:
        require_positive("flange_width", self.flange_width)
        require_positive("height", self.height)
        require_positive("flange_thickness", self.flange_thickness)
        require_positive("web_thickness", self.web_thickness)
        if self.flange_thickness >= self.height:
            raise ValueError("flange_thickness must be less than the height")
        if self.web_thickness >= self.flange_width:
            raise ValueError("web_thickness must be smaller than flange_width")

    @property
    def _web_height(self) -> float:
        return self.height - self.flange_thickness

    @property
    def _flange_area(self) -> float:
        return self.flange_width * self.flange_thickness

    @property
    def _web_area(self) -> float:
        return self.web_thickness * self._web_height

    @property
    def top_fiber_distance(self) -> float:
        """Distance from the top of the flange down to the neutral axis."""
        flange_first_moment = self._flange_area * self.flange_thickness / 2
        web_first_moment = self._web_area * (
            self.flange_thickness + self._web_height / 2
        )
        return (flange_first_moment + web_first_moment) / (
            self._flange_area + self._web_area
        )

    @property
    def inertia(self) -> float:
        # Parallel axis theorem: each part's own I plus area × offset².
        neutral_axis = self.top_fiber_distance
        flange_offset = neutral_axis - self.flange_thickness / 2
        web_offset = self.flange_thickness + self._web_height / 2 - neutral_axis
        flange = (
            self.flange_width * self.flange_thickness**3 / 12
            + self._flange_area * flange_offset**2
        )
        web = (
            self.web_thickness * self._web_height**3 / 12
            + self._web_area * web_offset**2
        )
        return flange + web


CrossSection = Rectangle | Circle | HollowCircle | HollowRectangle | IBeam | TSection


@dataclass(frozen=True)
class Beam:
    length: float
    cross_section: CrossSection

    def __post_init__(self) -> None:
        require_positive("length", self.length)
        if not isinstance(self.cross_section, CrossSection):
            raise TypeError(
                "cross_section must be a Rectangle, Circle, HollowCircle, "
                "HollowRectangle, IBeam, or TSection"
            )
