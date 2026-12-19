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
class _FlangedSection(_SymmetricSection):
    """Two equal flanges joined by a web, bending about the axis parallel to them."""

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
class IBeam(_FlangedSection):
    """I-section with the web centered on the flanges."""


@dataclass(frozen=True)
class CChannel(_FlangedSection):
    """C-section with the web along one edge of the flanges.

    Assumes the load passes through the shear center, so the section doesn't twist.
    """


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


@dataclass(frozen=True)
class LSection:
    """L-section with a vertical leg and a horizontal leg along the bottom.

    I is about the horizontal centroidal axis, which assumes the beam is braced
    against sideways deflection and twist.
    """

    width: float
    height: float
    thickness: float

    def __post_init__(self) -> None:
        require_positive("width", self.width)
        require_positive("height", self.height)
        require_positive("thickness", self.thickness)
        if self.thickness >= min(self.width, self.height):
            raise ValueError("thickness must be smaller than the width and height")

    @property
    def _vertical_area(self) -> float:
        return self.thickness * self.height

    @property
    def _horizontal_area(self) -> float:
        # Excludes the corner, which the vertical leg already covers.
        return (self.width - self.thickness) * self.thickness

    @property
    def top_fiber_distance(self) -> float:
        """Distance from the top of the vertical leg down to the neutral axis."""
        vertical_first_moment = self._vertical_area * self.height / 2
        horizontal_first_moment = self._horizontal_area * (
            self.height - self.thickness / 2
        )
        return (vertical_first_moment + horizontal_first_moment) / (
            self._vertical_area + self._horizontal_area
        )

    @property
    def inertia(self) -> float:
        # Parallel axis theorem: each part's own I plus area × offset².
        neutral_axis = self.top_fiber_distance
        vertical_offset = self.height / 2 - neutral_axis
        horizontal_offset = self.height - self.thickness / 2 - neutral_axis
        vertical = (
            self.thickness * self.height**3 / 12
            + self._vertical_area * vertical_offset**2
        )
        horizontal = (
            self.width - self.thickness
        ) * self.thickness**3 / 12 + self._horizontal_area * horizontal_offset**2
        return vertical + horizontal


@dataclass(frozen=True)
class UChannel:
    """U-section with a base along the bottom and two walls, open at the top."""

    width: float
    height: float
    thickness: float

    def __post_init__(self) -> None:
        require_positive("width", self.width)
        require_positive("height", self.height)
        require_positive("thickness", self.thickness)
        if 2 * self.thickness >= self.width:
            raise ValueError("thickness must be less than half the width")
        if self.thickness >= self.height:
            raise ValueError("thickness must be smaller than the height")

    @property
    def _wall_height(self) -> float:
        # Walls stop at the base, which spans the full width.
        return self.height - self.thickness

    @property
    def _base_area(self) -> float:
        return self.width * self.thickness

    @property
    def _walls_area(self) -> float:
        return 2 * self.thickness * self._wall_height

    @property
    def top_fiber_distance(self) -> float:
        """Distance from the top of the walls down to the neutral axis."""
        base_first_moment = self._base_area * (self.height - self.thickness / 2)
        walls_first_moment = self._walls_area * self._wall_height / 2
        return (base_first_moment + walls_first_moment) / (
            self._base_area + self._walls_area
        )

    @property
    def inertia(self) -> float:
        # Parallel axis theorem: each part's own I plus area × offset².
        neutral_axis = self.top_fiber_distance
        base_offset = self.height - self.thickness / 2 - neutral_axis
        walls_offset = neutral_axis - self._wall_height / 2
        base = self.width * self.thickness**3 / 12 + self._base_area * base_offset**2
        walls = (
            2 * self.thickness * self._wall_height**3 / 12
            + self._walls_area * walls_offset**2
        )
        return base + walls


CrossSection = (
    Rectangle
    | Circle
    | HollowCircle
    | HollowRectangle
    | IBeam
    | CChannel
    | TSection
    | LSection
    | UChannel
)


@dataclass(frozen=True)
class Beam:
    length: float
    cross_section: CrossSection

    def __post_init__(self) -> None:
        require_positive("length", self.length)
        if not isinstance(self.cross_section, CrossSection):
            raise TypeError("cross_section must be a valid cross section")
