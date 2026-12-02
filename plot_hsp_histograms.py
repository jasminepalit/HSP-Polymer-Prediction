from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def plot_hsp_functional_groups(
    dD_df: pd.DataFrame | pd.Series,
    dP_df: pd.DataFrame | pd.Series,
    dH_df: pd.DataFrame | pd.Series,
    type: str = "carbon",
    name: str = "Plots/hsp_histograms.png",
) -> None:
    """Plot value-frequency histograms for the three HSP predictions."""

    def as_frame(data: pd.DataFrame | pd.Series, label: str) -> pd.DataFrame:
        if isinstance(data, pd.Series):
            return data.to_frame(name=data.name or label)
        return data

    datasets = [
        (as_frame(dD_df, "dD"), r"$\delta D$"),
        (as_frame(dP_df, "dP"), r"$\delta P$"),
        (as_frame(dH_df, "dH"), r"$\delta H$"),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(18, 6))

    for (frame, title), ax in zip(datasets, axes):
        has_values = False

        for column in frame.columns:
            values = (
                pd.to_numeric(frame[column], errors="coerce")
                .replace([np.inf, -np.inf], np.nan)
                .dropna()
            )
            if values.empty:
                continue

            ax.hist(values, bins="auto", alpha=0.65, edgecolor="black", label=str(column))
            has_values = True

        ax.set_title(title)
        ax.set_xlabel(f"Predicted value (MPa$^{{1/2}}$)")
        ax.set_ylabel("Frequency")
        ax.grid(axis="y", linestyle="--", alpha=0.3)
        if has_values:
            ax.legend(title="Series")

    plot_title = {
        "carbon": "HSP Prediction Value Frequencies Across Carbon Numbers",
        "monomer": "HSP Prediction Value Frequencies Across Chain Lengths",
        "copolymer": "HSP Prediction Value Frequencies Across Copolymer Sequences",
    }.get(type, "HSP Prediction Value Frequencies")
    fig.suptitle(plot_title, fontsize=16)
    fig.tight_layout(rect=[0, 0, 1, 0.94])

    output_path = Path(name)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
