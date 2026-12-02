import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

label_dict = {
    'carbon': {
        'main_title': "HSP Predictions For Specific Functional Groups Across Carbon Numbers",

        'x-axis': "Carbon Number",
        'file_name': "Plots/carbon_plot_2.png",
    },
    'monomer': {
        'main_title': "HSP Predictions For Monomers Across Chain Length",
        'x-axis': "Chain Length",
        'y-axis': "Predicted Value",
        'file_name': "Plots/monomer_plot_5.png",
    },
    'copolymer': {
        'main_title': "HSP Predictions Across Random Copolymer Sequences",
        'x-axis': "Shuffle",
        'y-axis': "Predicted Value",
        'file_name': "Plots/copolymer_plot.png",
    }
}


dD_RMSE = 0.679
dP_RMSE = 1.882
dH_RMSE = 1.008

def plot_hsp_functional_groups(dD_df, dP_df, dH_df, type='carbon', name='Plots/monomer_plot_6.png'):
    """
    Plot HSP predictions with translucent ±RMSE bands.

    The center of each band is the predicted value, extending
    ± the corresponding model's RMSE.
    """

    def prepare_df(df):
        plot_df = df.copy()
        plot_df.index = pd.to_numeric(plot_df.index, errors="coerce")
        plot_df = plot_df.loc[plot_df.index.notna()]
        plot_df = plot_df.sort_index()
        return plot_df

    dD_df = prepare_df(dD_df)
    dP_df = prepare_df(dP_df)
    dH_df = prepare_df(dH_df)

    # RMSE for each HSP model
    rmse_values = {
        "dD": dD_RMSE,
        "dP": dP_RMSE,
        "dH": dH_RMSE,
    }

    # Use the same color for each functional group in all plots
    all_groups = sorted(
        set(dD_df.columns)
        | set(dP_df.columns)
        | set(dH_df.columns)
    )

    cmap = plt.get_cmap("tab20")
    group_colors = {
        group: cmap(i % cmap.N)
        for i, group in enumerate(all_groups)
    }

    # Create figure
    fig, axes = plt.subplots(
        1, 3,
        figsize=(18, 7),
        sharex=True
    )

    datasets = [
        (dD_df, r"$\delta D$", axes[0], rmse_values["dD"]),
        (dP_df, r"$\delta P$", axes[1], rmse_values["dP"]),
        (dH_df, r"$\delta H$", axes[2], rmse_values["dH"]),
    ]

    for df, title, ax, rmse in datasets:

        for group in df.columns:
            series = df[group].dropna()

            if series.empty:
                continue

            x = series.index.to_numpy(dtype=float)
            y = series.to_numpy(dtype=float)
            color = group_colors[group]

            # Translucent band extending ±RMSE around each prediction
            ax.fill_between(
                x,
                y - rmse,
                y + rmse,
                color=color,
                alpha=0.22,
                linewidth=0
            )

            # Center line showing the predicted values
            ax.plot(
                x,
                y,
                color=color,
                linewidth=1.5,
                label=group
            )

        ax.set_title(title, fontsize=13)
        ax.set_xlabel(
            label_dict.get(type, {}).get("x-axis", "Carbon Number"),
            fontsize=11
        )
        ax.set_ylabel(
            label_dict.get(type, {}).get("y-axis", "Predicted Value"),
            fontsize=11
        )

        ax.grid(True, linestyle="--", alpha=0.3)

        # Show integer x-axis ticks
        ticks = sorted(
            set(dD_df.index)
            | set(dP_df.index)
            | set(dH_df.index)
        )

        if ticks:
            ax.set_xticks(
                ticks if len(ticks) <= 10
                else np.linspace(
                    min(ticks), max(ticks), 10, dtype=int
                )
            )

    # Overall title
    title = label_dict.get(type, {}).get(
        "main_title", "HSP Predictions"
    )
    fig.suptitle(title, fontsize=16, y=0.98)

    # Shared legend for all functional groups
    legend_handles = [
        plt.Line2D(
            [0], [0],
            color=group_colors[group],
            linewidth=2,
            label=group
        )
        for group in all_groups
    ]

    fig.legend(
        handles=legend_handles,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.01),
        ncol=4,
        frameon=True,
        title={
            "monomer": "Monomers",
            "copolymer": "Copolymer",
        }.get(type, "Functional Groups")
    )

    plt.tight_layout(rect=[0, 0.12, 1, 0.94])

    filename = name

    from pathlib import Path
    Path(filename).parent.mkdir(parents=True, exist_ok=True)

    plt.savefig(filename, dpi=300, bbox_inches="tight")
    plt.show()
'''
def plot_hsp_functional_groups(dD_df, dP_df, dH_df, type='carbon'):
    """
    Plot HSP predictions for functional groups across carbon numbers.

    Parameters
    ----------
    dD_df : pandas.DataFrame
        δD values. Index should be carbon number, columns functional groups.

    dP_df : pandas.DataFrame
        δP values. Index should be carbon number, columns functional groups.

    dH_df : pandas.DataFrame
        δH values. Index should be carbon number, columns functional groups.
    """

    # ---------------------------------------------------------
    # Make sure the carbon number is available as a numeric x-axis
    # ---------------------------------------------------------
    def prepare_df(df):
        plot_df = df.copy()

        # Convert index to numeric carbon numbers
        plot_df.index = pd.to_numeric(plot_df.index, errors="coerce")

        # Remove rows where carbon number could not be converted
        plot_df = plot_df.loc[plot_df.index.notna()]

        # Sort by carbon number
        plot_df = plot_df.sort_index()

        return plot_df

    dD_df = prepare_df(dD_df)
    dP_df = prepare_df(dP_df)
    dH_df = prepare_df(dH_df)

    # ---------------------------------------------------------
    # Use the same colors for the same functional group
    # across all three plots
    # ---------------------------------------------------------
    all_groups = sorted(
        set(dD_df.columns)
        | set(dP_df.columns)
        | set(dH_df.columns)
    )

    # Use a qualitative Matplotlib colormap
    cmap = plt.get_cmap("tab20")

    group_colors = {
        group: cmap(i % cmap.N)
        for i, group in enumerate(all_groups)
    }

    # ---------------------------------------------------------
    # Create figure
    # ---------------------------------------------------------
    fig, axes = plt.subplots(
        1,
        3,
        figsize=(18, 7),
        sharex=True
    )

    # ---------------------------------------------------------
    # Plot each HSP parameter
    # ---------------------------------------------------------
    datasets = [
        (dD_df, r"$\delta D$", axes[0]),
        (dP_df, r"$\delta P$", axes[1]),
        (dH_df, r"$\delta H$", axes[2]),
    ]

    for df, title, ax in datasets:

        for group in df.columns:

            # Drop NaN values for this functional group
            series = df[group].dropna()

            if series.empty:
                continue

            ax.plot(
                series.index,
                series.values,
                marker="o",
                linestyle="-",
                linewidth=1.5,
                markersize=5,
                color=group_colors[group],
                label=group
            )

        ax.set_title(title, fontsize=13)

        ax.set_xlabel(label_dict.get(type, {}).get('x-axis', "Carbon Number"), fontsize=11)
        ax.set_ylabel("Predicted Value", fontsize=11)

        ax.grid(
            True,
            linestyle="--",
            alpha=0.3
        )

        # Make sure carbon numbers are shown as integers


        ticks = sorted(set(dD_df.index) | set(dP_df.index) | set(dH_df.index))
        ax.set_xticks(ticks if len(ticks) <= 10 else np.linspace(min(ticks), max(ticks), 10, dtype=int))

    # ---------------------------------------------------------
    # Overall figure title
    # ---------------------------------------------------------
    title = label_dict.get(type, {}).get('main_title', "HSP Predictions")
    fig.suptitle(
        title,
        fontsize=16,
        y=0.98
    )

    # ---------------------------------------------------------
    # One comprehensive legend at the bottom
    # ---------------------------------------------------------
    legend_handles = [
        plt.Line2D(
            [0],
            [0],
            color=group_colors[group],
            marker="o",
            linestyle="-",
            linewidth=1.5,
            markersize=5,
            label=group
        )
        for group in all_groups
    ]

    fig.legend(
        handles=legend_handles,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.01),
        ncol=4,
        frameon=True,
        title="Functional Groups"
    )

    # Leave room for title and legend
    plt.tight_layout(
        rect=[0, 0.12, 1, 0.94]
    )

    plt.savefig(label_dict.get(type, {}).get('file_name', "Plots/carbon_plot.png"), dpi=300, bbox_inches="tight")
    plt.show()
'''