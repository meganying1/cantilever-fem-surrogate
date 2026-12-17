from dataclasses import dataclass


@dataclass(frozen=True)
class Material:
    youngs_modulus: float  # Pa
