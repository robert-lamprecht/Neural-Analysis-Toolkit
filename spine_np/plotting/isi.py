import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def plot_isi_stats(
    isi_df,
    condition_order=None,
    metrics=None,
    figsize=None,
    palette=None,
    unit_alpha=0.15,
    title=None,
):
    """Spaghetti + mean±SEM plot of ISI statistics across conditions.

    Two panels are drawn side by side: CV2 (local coefficient of variation,
    left) and burst index (right).  Each grey line is one unit tracked across
    conditions; the coloured line + shaded band shows mean ± SEM.

    Parameters
    ----------
    isi_df : pd.DataFrame
        Output of :func:`~spine_np.analysis.compute_isi_stats`.
    condition_order : list, optional
        Order of conditions on the x-axis.  Defaults to the order found in
        the DataFrame.
    metrics : list, optional
        Which metrics to plot.  Defaults to ``['cv2', 'burst_index']``.
    figsize : tuple, optional
        Figure size.  Defaults to ``(4 * n_panels, 4.5)``.
    palette : list, optional
        One colour per condition.  Defaults to a built-in palette.
    unit_alpha : float
        Opacity of individual unit spaghetti lines. Default 0.15.
    title : str, optional
        Overall figure suptitle.

    Returns
    -------
    fig, axes : Figure and array of Axes.
    """
    if metrics is None:
        metrics = ['cv2', 'burst_index']

    metric_labels = {
        'cv2':           'CV2 (local variability)',
        'burst_index':   'Burst index (ISI < 10 ms)',
        'median_isi_ms': 'Median ISI (ms)',
    }

    if condition_order is None:
        condition_order = list(isi_df['condition'].unique())

    if palette is None:
        palette = ['#546E7A', '#E53935', '#1E88E5']
    cond_colors = {c: palette[i % len(palette)] for i, c in enumerate(condition_order)}

    n_panels = len(metrics)
    if figsize is None:
        figsize = (4 * n_panels, 4.5)

    fig, axes = plt.subplots(1, n_panels, figsize=figsize)
    if n_panels == 1:
        axes = [axes]

    x = np.arange(len(condition_order))

    for ax, metric in zip(axes, metrics):
        pivot = (
            isi_df.pivot_table(
                index='cluster_id', columns='condition',
                values=metric, aggfunc='mean',
            )
            .reindex(columns=condition_order)
        )

        # Spaghetti: units present in at least 2 conditions
        for _, row in pivot.dropna(thresh=2).iterrows():
            vals = row.reindex(condition_order).values.astype(float)
            mask = ~np.isnan(vals)
            ax.plot(x[mask], vals[mask], color='#90A4AE',
                    linewidth=0.6, alpha=unit_alpha, zorder=1)

        # Mean ± SEM per condition
        means = pivot.mean()
        sems  = pivot.sem()
        mean_vals = np.array([means.get(c, np.nan) for c in condition_order], dtype=float)
        sem_vals  = np.array([sems.get(c,  np.nan) for c in condition_order], dtype=float)

        ax.plot(x, mean_vals, color='#263238', linewidth=2.2, zorder=3,
                marker='o', markersize=5)
        ax.fill_between(x, mean_vals - sem_vals, mean_vals + sem_vals,
                        color='#455A64', alpha=0.2, zorder=2)

        # Coloured dots at each condition mean
        for xi, cond in enumerate(condition_order):
            if not np.isnan(mean_vals[xi]):
                ax.scatter(xi, mean_vals[xi], color=cond_colors[cond],
                           s=60, zorder=4, edgecolors='white', linewidths=1.2)

        n_units = int(pivot.notna().all(axis=1).sum())
        ax.set_xticks(x)
        ax.set_xticklabels(condition_order, fontsize=10)
        ax.set_ylabel(metric_labels.get(metric, metric), fontsize=10)
        ax.set_xlim(-0.4, len(condition_order) - 0.6)
        ax.set_title(f"n = {n_units} units (all conditions)", fontsize=9, color='#555555')
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)

    if title:
        fig.suptitle(title, fontsize=12, y=1.02)

    fig.tight_layout()
    plt.show()
    return fig, axes


def plot_population_acg(
    acg_result,
    condition_order=None,
    figsize=(7, 4),
    palette=None,
    alpha_fill=0.2,
    title=None,
):
    """Overlaid population autocorrelogram (ACG) per condition.

    Plots the Poisson-normalised mean ACG for each condition as a solid line
    with a shaded ±SEM band.  A horizontal dashed line at y = 1 marks the
    Poisson baseline (no temporal structure).

    Parameters
    ----------
    acg_result : dict
        Output of :func:`~spine_np.analysis.compute_population_acg`.
        ``{condition: {'bin_centers_ms', 'mean_acg', 'sem_acg', 'n_units'}}``.
    condition_order : list, optional
        Order in which conditions are plotted. Defaults to dict key order.
    figsize : tuple
        Figure size. Default (7, 4).
    palette : list, optional
        One colour per condition. Defaults to a built-in palette.
    alpha_fill : float
        Opacity of the SEM shading. Default 0.2.
    title : str, optional
        Plot title.

    Returns
    -------
    fig, ax
    """
    if condition_order is None:
        condition_order = list(acg_result.keys())

    if palette is None:
        palette = ['#546E7A', '#E53935', '#1E88E5']
    cond_colors = {c: palette[i % len(palette)] for i, c in enumerate(condition_order)}

    fig, ax = plt.subplots(figsize=figsize)

    # Poisson baseline
    ax.axhline(1.0, color='#B0BEC5', linestyle='--', linewidth=1.0,
               zorder=0, label='Poisson baseline')

    for cond in condition_order:
        if cond not in acg_result:
            continue
        d = acg_result[cond]
        lags  = d['bin_centers_ms']
        mean  = d['mean_acg']
        sem   = d['sem_acg']
        n     = d['n_units']
        color = cond_colors[cond]

        ax.plot(lags, mean, color=color, linewidth=1.8, zorder=2,
                label=f"{cond}  (n={n})")
        ax.fill_between(lags, mean - sem, mean + sem,
                        color=color, alpha=alpha_fill, zorder=1)

    ax.set_xlabel('Lag (ms)', fontsize=11)
    ax.set_ylabel('Normalised ACG', fontsize=11)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.legend(fontsize=9, frameon=False)

    if title:
        ax.set_title(title, fontsize=11)

    fig.tight_layout()
    plt.show()
    return fig, ax
