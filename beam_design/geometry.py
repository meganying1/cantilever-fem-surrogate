"""Beam dimensions in meters and second moments of area in m⁴."""

from abc import ABC, abstractmethod
from dataclasses import astuple, dataclass
from math import pi
from typing import TYPE_CHECKING

from ._validation import require_position, require_positive


@dataclass(frozen=True)
class CrossSection(ABC):
    """Base for sections; subclasses define height, inertia and top_fiber_distance."""

    # Height can be a dimension field or a computed property (circles).
    if TYPE_CHECKING:

        @property
        def height(self) -> float: ...

    @property
    @abstractmethod
    def inertia(self) -> float: ...

    @property
    @abstractmethod
    def top_fiber_distance(self) -> float: ...

    @property
    def bottom_fiber_distance(self) -> float:
        return self.height - self.top_fiber_distance

    @property
    def extreme_fiber_offset(self) -> float:
        """Signed distance from the neutral axis to the farthest fiber, positive up."""
        return max(self.top_fiber_distance, -self.bottom_fiber_distance, key=abs)


class _SymmetricSection(CrossSection):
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


class _RectangleComposite(CrossSection, ABC):
    """Section made of non-overlapping rectangles."""

    @abstractmethod
    def _parts(self) -> list[tuple[float, float, float]]:
        """Return (width, height, depth of its top below the section top) per part."""

    @property
    def top_fiber_distance(self) -> float:
        """Distance from the section top down to the neutral axis."""
        parts = self._parts()
        first_moment = sum(w * h * (depth + h / 2) for w, h, depth in parts)
        return first_moment / sum(w * h for w, h, _ in parts)

    @property
    def inertia(self) -> float:
        # Parallel axis theorem: each part's own I plus area × offset².
        neutral_axis = self.top_fiber_distance
        return sum(
            w * h**3 / 12 + w * h * (depth + h / 2 - neutral_axis) ** 2
            for w, h, depth in self._parts()
        )


@dataclass(frozen=True)
class TSection(_RectangleComposite):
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

    def _parts(self) -> list[tuple[float, float, float]]:
        web_height = self.height - self.flange_thickness
        return [
            (self.flange_width, self.flange_thickness, 0.0),
            (self.web_thickness, web_height, self.flange_thickness),
        ]


@dataclass(frozen=True)
class LSection(_RectangleComposite):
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

    def _parts(self) -> list[tuple[float, float, float]]:
        # The horizontal leg excludes the corner, which the vertical leg covers.
        return [
            (self.thickness, self.height, 0.0),
            (self.width - self.thickness, self.thickness, self.height - self.thickness),
        ]


@dataclass(frozen=True)
class UChannel(_RectangleComposite):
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

    def _parts(self) -> list[tuple[float, float, float]]:
        # Both walls act as one part; the base spans the full width below them.
        wall_height = self.height - self.thickness
        return [
            (2 * self.thickness, wall_height, 0.0),
            (self.width, self.thickness, wall_height),
        ]


@dataclass(frozen=True)
class Beam:
    length: float
    cross_section: CrossSection

    def __post_init__(self) -> None:
        require_positive("length", self.length)
        if not isinstance(self.cross_section, CrossSection):
            raise TypeError("cross_section must be a valid cross section")

    def section_at(self, x: float) -> CrossSection:
        """Return the cross section at x meters from the fixed end."""
        require_position(x, self.length)
        return self.cross_section


@dataclass(frozen=True)
class TaperedBeam:
    """Cantilever whose dimensions change linearly from the wall to the tip.

    The root section, at the wall, must have a larger inertia than the tip section.
    """

    length: float
    root_section: CrossSection
    tip_section: CrossSection

    def __post_init__(self) -> None:
        require_positive("length", self.length)
        for name in ("root_section", "tip_section"):
            if not isinstance(getattr(self, name), CrossSection):
                raise TypeError(f"{name} must be a valid cross section")
        if type(self.root_section) is not type(self.tip_section):
            raise TypeError("root_section and tip_section must be the same type")
        if self.root_section.inertia <= self.tip_section.inertia:
            raise ValueError("root_section must have a larger inertia than tip_section")

    def section_at(self, x: float) -> CrossSection:
        """Return the cross section at x meters from the fixed end."""
        require_position(x, self.length)
        # Section limits are linear in the dimensions, so every blend of two valid
        # sections is valid too.
        t = x / self.length
        pairs = zip(astuple(self.root_section), astuple(self.tip_section), strict=True)
        return type(self.root_section)(*((1 - t) * a + t * b for a, b in pairs))
