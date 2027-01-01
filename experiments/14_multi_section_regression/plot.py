"""Compare normalized raw regression errors across section families."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from beam_design.dataset import TARGET_COLUMNS
from experiments.plotting import COLORS, save

SECTION_LABELS = {
    "HollowCircle": "Hollow circle",
    "HollowRectangle": "Hollow rectangle",
    "IBeam": "I-beam",
    "CChannel": "C-channel",
    "TSection": "T-section",
    "LSection": "L-section",
    "UChannel": "U-channel",
}


def plot_section_errors(validation: pd.DataFrame, raw: pd.DataFrame) -> None:
    actual = validation[TARGET_COLUMNS]
    # The sum of positive targets is also the total error of predicting zero.
    errors = (raw - actual).abs().groupby(validation.section, sort=False).sum()
    baseline = actual.groupby(validation.section, sort=False).sum()
    normalized = 100 * errors / baseline
    fig, ax = plt.subplots(figsize=(9, 6), layout="constrained")
    rows = np.arange(len(normalized))
    ax.axvline(
        100, color="0.4", ls="--", lw=1.2, label="Zero-prediction baseline (100%)"
    )
    for i, (target, marker) in enumerate(
        [("Tip deflection", "o"), ("Peak stress", "D")]
    ):
        ax.scatter(
            normalized.iloc[:, i],
            rows + (i - 0.5) * 0.22,
            color=COLORS[i],
            marker=marker,
            label=target,
            s=48,
            zorder=3,
        )
    ax.set(
        yticks=rows,
        yticklabels=[SECTION_LABELS.get(n, n) for n in normalized.index],
        xlim=(0, max(200, normalized.max().max() * 1.08)),
        xlabel="MAE / mean analytical response (%)",
        title="Raw linear regression error by cross-section",
    )
    ax.invert_yaxis()
    fig.legend(loc="outside lower center", ncol=3, fontsize=10)
    save(fig, __file__, "section_errors")
