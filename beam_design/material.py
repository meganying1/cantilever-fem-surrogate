from dataclasses import dataclass

from ._validation import require_positive


@dataclass(frozen=True)
class Material:
    youngs_modulus: float  # Pa

    def __post_init__(self) -> None:
        require_positive("youngs_modulus", self.youngs_modulus)
