"""Shared styling and output paths for experiment figures."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

COLORS = ("#28668c", "#bf6534", "#36866a", "#8964a3")


def setup() -> None:
    plt.rcParams.update(
        {
            "font.size": 11,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.18,
            "axes.axisbelow": True,
            "legend.frameon": False,
            "figure.dpi": 120,
            "savefig.dpi": 200,
            "axes.prop_cycle": plt.cycler(color=COLORS),
        }
    )


def save(fig, source: str, name: str) -> None:
    root = Path(__file__).resolve().parents[1]
    path = root / "figures" / Path(source).parent.name / f"{name}.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(path.relative_to(root))
