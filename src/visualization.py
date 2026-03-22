
import matplotlib.pyplot as plt
import os
import pandas as pd


def plot_fairness_metrics(metrics_dict, attribute_name, save_path=None):
    metrics = list(metrics_dict.keys())
    values = list(metrics_dict.values())

    thresholds = {
        "Statistical Parity Difference": (-0.1, 0.1),
        "Equal Opportunity Difference": (-0.1, 0.1),
        "Average Odds Difference": (-0.1, 0.1),
        "Disparate Impact": (0.8, 1.25),
        "Theil Index": (0, 0.3),
    }

    fig, axs = plt.subplots(1, 5, figsize=(18, 4))
    fig.suptitle(f"Fairness Metrics: {attribute_name}", fontsize=14)

    for i, metric in enumerate(metrics):
        value = float(values[i])
        ax = axs[i]

        ax.bar(0, value)
        ax.set_title(metric, fontsize=9)

        low, high = thresholds[metric]

        if metric != "Theil Index":
            ax.axhline(low, linestyle="--")
            ax.axhline(high, linestyle="--")
        else:
            ax.axhline(high, linestyle="--")

        if metric == "Disparate Impact":
            label = "Bias" if (value < 0.8 or value > 1.25) else "Fair"
        elif metric == "Theil Index":
            label = "Bias" if value > 0.3 else "Fair"
        else:
            label = "Bias" if (value < -0.1 or value > 0.1) else "Fair"

        ax.text(0, value, f"{value:.3f}\n{label}", ha="center")
        ax.set_xticks([])

    plt.tight_layout()

    #save figure
    if save_path:
        os.makedirs(save_path, exist_ok=True)
        filename = os.path.join(save_path, f"{attribute_name}.png")
        plt.savefig(filename)
        print(f"Saved plot: {filename}")

    plt.show()
