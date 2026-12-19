"""Transverse loads on a cantilever, positive downward."""

from dataclasses import dataclass


class Load:
    """Base for loads; subclasses define moment."""


@dataclass(frozen=True)
class TipLoad(Load):
    force_n: float  # N at the free end

    def moment(self, length: float, x: float) -> float:
        """Return bending moment in N·m at x meters from the fixed end."""
        return self.force_n * (length - x)


@dataclass(frozen=True)
class DistributedLoad(Load):
    force_n_per_m: float  # N/m along the whole span

    def moment(self, length: float, x: float) -> float:
        """Return bending moment in N·m at x meters from the fixed end."""
        # The load beyond x, w (L - x), acts at its midpoint, (L - x) / 2 away.
        return self.force_n_per_m * (length - x) ** 2 / 2
