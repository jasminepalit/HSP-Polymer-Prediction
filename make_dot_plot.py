from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def plot_hsp_dot_plot(
    dD_df: pd.DataFrame | pd.Series,
    dP_df: pd.DataFrame | pd.Series,
    dH_df: pd.DataFrame | pd.Series,
    type: str = "carbon",
    name: str = "Plots/hsp_dot_plot.png",
    frac: float = 0.0,
) -> None:
    """Plot each HSP prediction as a dot, stacking equal values vertically."""

    def as_frame(data: pd.DataFrame | pd.Series, label: str) -> pd.DataFrame:
        if isinstance(data, pd.Series):
            return data.to_frame(name=data.name or label)
        return data

    datasets = [
        (as_frame(dD_df, "dD"), r"$\delta D$", "blue"),
        (as_frame(dP_df, "dP"), r"$\delta P$", "red"),
        (as_frame(dH_df, "dH"), r"$\delta H$", "green"),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(18, 6))

    for (frame, title, color), ax in zip(datasets, axes):
        stack_heights: defaultdict[float, int] = defaultdict(int)
        has_values = False

        for column in frame.columns:
            values = (
                pd.to_numeric(frame[column], errors="coerce")
                .replace([np.inf, -np.inf], np.nan)
                .dropna()
            )
            if values.empty:
                continue

            x_values = values.to_numpy()
            y_values = []
            for value in x_values:
                stack_heights[value] += 1
                y_values.append(stack_heights[value])

            ax.scatter(
                x_values,
                y_values,
                s=22,
                alpha=0.75,
                color=color,
                label=str(column),
            )
            has_values = True

        ax.set_title(title, fontsize=18)
        ax.set_xlabel(r"Predicted value (MPa$^{1/2}$)", fontsize=18)
        ax.set_ylabel("Frequency", fontsize=18)
        ax.tick_params(axis="both", which="major", labelsize=16)
        # ax.grid(axis="y", linestyle="--", alpha=0.3)
        # if has_values:
        #     ax.legend(title="Series")

    plot_title = {
        "carbon": "HSP Prediction Value Dot Plots Across Carbon Numbers",
        "monomer": "HSP Prediction Value Dot Plots Across Chain Lengths",
        "copolymer": f"HSP Prediction Value Dot Plots Across Copolymer Sequences of PLGA with {100*frac} % PLA",
    }.get(type, "HSP Prediction Value Dot Plots")
    fig.suptitle(plot_title, fontsize=24)
    fig.tight_layout(rect=[0, 0, 1, 0.94])

    output_path = Path(name)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    all_data = pd.read_csv("Data/PLGA_Predictions.csv")

    pla_fracs = [0.25, 0.5, 0.75]

    for pla_frac in pla_fracs:
        subset = all_data[all_data["PLA Fraction"] == pla_frac]

        plot_hsp_dot_plot(
            dD_df=subset["Predicted_dD"],
            dP_df=subset["Predicted_DP"],
            dH_df=subset["Predicted_dH"],
            type="copolymer",
            name=f"Plots/copolymer_dot_plot_PLGA_{pla_frac}.png",
        )


if __name__ == "__main__":
    main()
