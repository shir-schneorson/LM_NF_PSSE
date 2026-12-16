"""Figure rendering for the observability sweep (paper Figures 1 and 2).

`plot_rmse_vs_observability` draws RMSE vs. observability for the three
generative-prior estimators compared in the paper -- LMGS, LMNF-NLD, LMNF --
and saves both PNG and PDF. Kept separate from `run_experiments.py` so the
experiment runner and the plotting style live in different places.
"""

import numpy as np
import matplotlib.pyplot as plt


# Paper display names for the figure methods.
FIGURE_LABELS = {
    "lm_gs": "LMGS",
    "lm_nf_nld": "LMNF-NLD",
    "lm_nf": "LMNF",
}

_MARKERS = {"lm_gs": "o", "lm_nf_nld": "D", "lm_nf": "s"}
_LINESTYLES = {"lm_gs": "--", "lm_nf_nld": (0, (6, 1)), "lm_nf": "-"}


def plot_rmse_vs_observability(stats_by_obs, save_path_png, save_path_pdf,
                               methods, show):
    """Plot mean RMSE vs. observability for each of `methods` (in legend order).

    `stats_by_obs` maps an observability level (str) to a dict with an
    ``"optimizers"`` sub-dict keyed by method, each holding ``"rmse_mean"``.
    """
    obs_levels = sorted(stats_by_obs.keys(), key=lambda o: float(o))
    obs_x = np.array([float(o) for o in obs_levels])
    eps = 1e-12  # guard for the log axis

    plt.rcParams.update({
        "font.size": 10, "axes.labelsize": 11, "legend.fontsize": 9,
        "xtick.labelsize": 9, "ytick.labelsize": 9,
    })
    plt.figure(figsize=(7.0, 4.0), dpi=300)
    colors = plt.cm.Set2.colors

    for i, method in enumerate(methods):
        y = np.array([stats_by_obs[o]["optimizers"][method]["rmse_mean"]
                      for o in obs_levels])
        y = np.maximum(y, eps)
        plt.plot(
            obs_x, y,
            label=FIGURE_LABELS[method],
            color=colors[i % len(colors)],
            linewidth=2.0,
            linestyle=_LINESTYLES[method],
            marker=_MARKERS[method],
            markersize=6.5, markeredgewidth=1.0,
        )

    plt.xlabel("Observability")
    plt.ylabel("RMSE")
    plt.grid(True, which="both", linestyle="--", linewidth=0.6, alpha=0.4)
    plt.tick_params(direction="in", length=4, width=0.8, which="both",
                    top=True, right=True)
    plt.legend(loc="best", frameon=True, framealpha=0.9, ncol=2)
    plt.tight_layout()

    plt.savefig(save_path_png, bbox_inches="tight")
    plt.savefig(save_path_pdf, bbox_inches="tight")
    if show:
        plt.show()
    plt.close()
