"""Transverse loads on a cantilever, positive downward."""

from abc import ABC, abstractmethod
from dataclasses import dataclass

from ._validation import require_finite


class Load(ABC):
    """Base for loads; subclasses define moment."""

    @abstractmethod
    def moment(self, length: float, x: float) -> float: ...


@dataclass(frozen=True)
class TipLoad(Load):
    force_n: float  # N at the free end

    def __post_init__(self) -> None:
        require_finite("force_n", self.force_n)

    def moment(self, length: float, x: float) -> float:
        """Return bending moment in N·m at x meters from the fixed end."""
        return self.force_n * (length - x)


@dataclass(frozen=True)
class DistributedLoad(Load):
    force_n_per_m: float  # N/m along the whole span

    def __post_init__(self) -> None:
        require_finite("force_n_per_m", self.force_n_per_m)

    def moment(self, length: float, x: float) -> float:
        """Return bending moment in N·m at x meters from the fixed end."""
        # The load beyond x, w (L - x), acts at its midpoint, (L - x) / 2 away.
        return self.force_n_per_m * (length - x) ** 2 / 2
