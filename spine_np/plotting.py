import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def plot_drift_scatter(
    scatter_df: pd.DataFrame,
    title: str = None,
    stack_spacing: float = 3.0,
    show_colorbar: bool = False,
    injury_time: float = None,
    drug_time: float = None,
    shank_spacing: float = 50.0,
):
    """Generate a publication-ready drift scatter plot.

    Units are grouped by shank and displayed in vertically stacked sections
    (for visualisation purposes — not representing physical depth differences
    between shanks). Within each shank section, units are sorted by depth
    (shallow to deep, top to bottom).

    Parameters
    ----------
    scatter_df : pd.DataFrame
        Must contain columns: 'time_sec', 'depth_um', 'amplitude'.
        Optional: 'cluster_id', 'shank'.
    title : str, optional
        Plot title. If None, no title is shown.
    stack_spacing : float
        Vertical spacing (µm) between units at the same depth. Default 3.0.
    show_colorbar : bool
        Whether to show the amplitude colorbar. Default False.
    injury_time : float, optional
        Time (seconds) to mark with a vertical dashed line. Default None.
    drug_time : float, optional
        Time (seconds) to mark with a second vertical dashed line. Default None.
    shank_spacing : float
        Vertical gap (µm) between shank sections. Default 50.0.

    Returns
    -------
    fig, ax : matplotlib Figure and Axes
    """
    if scatter_df.empty:
        print("DataFrame is empty. Cannot generate plot.")
        return

    if 'cluster_id' in scatter_df.columns:
        print(f"Units represented : {scatter_df['cluster_id'].nunique()}")
    if 'shank' in scatter_df.columns:
        print(f"Shanks represented: {sorted(scatter_df['shank'].unique())}")

    fig, ax = plt.subplots(figsize=(16, 8))
    ax.grid(False)

    plot_df = scatter_df.copy()
    shank_boundaries = {}

    # --- Shank depth offsets ---
    if 'shank' in plot_df.columns:
        shanks = sorted(plot_df['shank'].unique())
        shank_offsets = {}
        cumulative_offset = 0

        for i, shank in enumerate(shanks):
            if i > 0:
                prev_max_depth = plot_df[plot_df['shank'] == shanks[i - 1]]['depth_um'].max()
                cumulative_offset += prev_max_depth + shank_spacing

            shank_offsets[shank] = cumulative_offset
            shank_data = plot_df[plot_df['shank'] == shank]
            shank_min = shank_data['depth_um'].min() + cumulative_offset
            shank_max = shank_data['depth_um'].max() + cumulative_offset
            shank_boundaries[shank] = {
                'min':    shank_min,
                'max':    shank_max,
                'middle': (shank_min + shank_max) / 2,
            }

        plot_df['shank_adjusted_depth'] = plot_df.apply(
            lambda row: row['depth_um'] + shank_offsets[row['shank']], axis=1
        )
    else:
        plot_df['shank_adjusted_depth'] = plot_df['depth_um']

    # --- Unit stacking at identical depths ---
    if 'cluster_id' in plot_df.columns:
        group_keys = ['shank', 'depth_um'] if 'shank' in plot_df.columns else ['depth_um']
        depth_cluster_groups = plot_df.groupby(group_keys)['cluster_id'].unique()

        cluster_offsets = {}
        for _, clusters in depth_cluster_groups.items():
            n = len(clusters)
            offsets = np.linspace(-stack_spacing * (n - 1) / 2,
                                   stack_spacing * (n - 1) / 2, n)
            for cluster_id, offset in zip(sorted(clusters), offsets):
                cluster_offsets[cluster_id] = offset

        plot_df['adjusted_depth'] = plot_df.apply(
            lambda row: row['shank_adjusted_depth'] + cluster_offsets[row['cluster_id']], axis=1
        )
    else:
        plot_df['adjusted_depth'] = plot_df['shank_adjusted_depth']
        print("Warning: no 'cluster_id' column found — units will not be stacked.")

    # --- Scatter data ---
    x_minutes = plot_df['time_sec'].to_numpy() / 60.0
    y = plot_df['adjusted_depth'].to_numpy()
    z = plot_df['amplitude'].to_numpy()

    # Amplitude colour mapping (mirrors Kilosort style)
    z_clipped = np.clip(z, 10, 100)
    amp_bins = np.logspace(np.log10(10), np.log10(100), 90)
    bin_indices = np.clip(np.digitize(z_clipped, amp_bins) - 1, 0, 89)
    cmap = plt.get_cmap('gray_r')
    spike_colors = cmap(np.linspace(0, 1, 90))[bin_indices]

    ax.scatter(x_minutes, y, c=spike_colors, s=2, alpha=0.5,
               marker='.', edgecolors='none', rasterized=True)

    # --- Event markers ---
    if injury_time is not None:
        ax.axvline(x=injury_time / 60.0, color='black', linestyle='--',
                   linewidth=1.5, alpha=0.8, zorder=10)
    if drug_time is not None:
        ax.axvline(x=drug_time / 60.0, color='steelblue', linestyle='--',
                   linewidth=1.5, alpha=0.8, zorder=10)

    # --- Axis limits ---
    ax.set_xlim(x_minutes.min(), x_minutes.max())
    ax.set_ylim(y.min(), y.max())

    # --- Shank labels ---
    if shank_boundaries:
        x_min, x_max = ax.get_xlim()
        tick_len = (x_max - x_min) * 0.01

        for shank, bounds in shank_boundaries.items():
            ax.plot([x_min - tick_len, x_min], [bounds['min'], bounds['min']],
                    color='black', linewidth=1.5, clip_on=False, zorder=100)
            ax.text(x_min - tick_len - (x_max - x_min) * 0.015, bounds['middle'],
                    str(int(shank)), ha='right', va='center',
                    fontsize=14, fontweight='bold', clip_on=False)

    # --- Formatting ---
    ax.set_xlabel("Time (min)", fontsize=12)
    ax.set_ylabel("")
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_visible(False)
    ax.set_yticks([])

    if title is not None:
        ax.set_title(title)

    if show_colorbar:
        sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(vmin=10, vmax=100))
        fig.colorbar(sm, ax=ax).set_label('Spike Amplitude (a.u.)')

    fig.tight_layout()
    plt.show()
    return fig, ax


def plot_drift_by_shank(
    scatter_df: pd.DataFrame,
    title: str = None,
    stack_spacing: float = 3.0,
    show_colorbar: bool = False,
    injury_time: float = None,
):
    """Generate a drift scatter plot with one subplot per shank.

    Each shank is shown in its own panel sharing a common time axis.
    The y-axis of each panel reflects true recording depth in µm.

    Parameters
    ----------
    scatter_df : pd.DataFrame
        Must contain columns: 'time_sec', 'depth_um', 'amplitude', 'shank'.
        Optional: 'cluster_id'.
    title : str, optional
        Overall figure title. If None, no title is shown.
    stack_spacing : float
        Vertical spacing (µm) between units at the same depth. Default 3.0.
    show_colorbar : bool
        Whether to show the amplitude colorbar on the rightmost panel. Default False.
    injury_time : float, optional
        Time (seconds) to mark with a vertical dashed line on all panels.

    Returns
    -------
    fig, axes : matplotlib Figure and array of Axes
    """
    if scatter_df.empty:
        print("DataFrame is empty. Cannot generate plot.")
        return

    if 'shank' not in scatter_df.columns:
        print("Error: 'shank' column required for plot_drift_by_shank.")
        return

    shanks = sorted(scatter_df['shank'].unique())
    n_shanks = len(shanks)

    if 'cluster_id' in scatter_df.columns:
        print(f"Units represented : {scatter_df['cluster_id'].nunique()}")
    print(f"Shanks represented: {shanks}")

    # --- Amplitude colour mapping (shared across all panels) ---
    cmap = plt.get_cmap('gray_r')
    amp_bins = np.logspace(np.log10(10), np.log10(100), 90)
    bin_colors = cmap(np.linspace(0, 1, 90))

    fig, axes = plt.subplots(
        1, n_shanks,
        figsize=(5 * n_shanks, 8),
        sharey=False,
        sharex=True,
    )
    if n_shanks == 1:
        axes = [axes]

    plot_df = scatter_df.copy()

    # --- Pre-compute stacking offsets per (shank, depth) ---
    cluster_offsets = {}
    if 'cluster_id' in plot_df.columns:
        groups = plot_df.groupby(['shank', 'depth_um'])['cluster_id'].unique()
        for _, clusters in groups.items():
            n = len(clusters)
            offsets = np.linspace(-stack_spacing * (n - 1) / 2,
                                   stack_spacing * (n - 1) / 2, n)
            for cluster_id, offset in zip(sorted(clusters), offsets):
                cluster_offsets[cluster_id] = offset

    x_all = plot_df['time_sec'].to_numpy() / 60.0

    for ax, shank in zip(axes, shanks):
        shank_df = plot_df[plot_df['shank'] == shank].copy()

        # Apply stacking
        if cluster_offsets:
            shank_df['adjusted_depth'] = shank_df.apply(
                lambda row: row['depth_um'] + cluster_offsets.get(row['cluster_id'], 0),
                axis=1,
            )
        else:
            shank_df['adjusted_depth'] = shank_df['depth_um']

        x = shank_df['time_sec'].to_numpy() / 60.0
        y = shank_df['adjusted_depth'].to_numpy()
        z = shank_df['amplitude'].to_numpy()

        z_clipped = np.clip(z, 10, 100)
        bin_indices = np.clip(np.digitize(z_clipped, amp_bins) - 1, 0, 89)
        spike_colors = bin_colors[bin_indices]

        ax.scatter(x, y, c=spike_colors, s=2, alpha=0.5,
                   marker='.', edgecolors='none', rasterized=True)
        ax.grid(False)

        if injury_time is not None:
            ax.axvline(x=injury_time / 60.0, color='black', linestyle='--',
                       linewidth=1.5, alpha=0.8, zorder=10)

        ax.set_xlim(x_all.min(), x_all.max())
        ax.set_ylim(y.min(), y.max())

        ax.set_title(f"Shank {int(shank)}", fontsize=13, fontweight='bold')
        ax.set_xlabel("Time (min)", fontsize=11)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)

        # Depth label only on the leftmost panel
        if ax is axes[0]:
            ax.set_ylabel("Depth (µm)", fontsize=11)
        else:
            ax.set_ylabel("")

    if title is not None:
        fig.suptitle(title, fontsize=14, y=1.01)

    if show_colorbar:
        sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(vmin=10, vmax=100))
        fig.colorbar(sm, ax=axes[-1]).set_label('Spike Amplitude (a.u.)')

    fig.tight_layout()
    plt.show()
    return fig, axes


def plot_firing_rates(
    fr_df: pd.DataFrame,
    condition_order: list = None,
    min_firing_rate: float = 0.0,
    unit_alpha: float = 0.15,
    unit_color: str = '#9E9E9E',
    mean_color: str = '#E53935',
    figsize: tuple = (7, 5),
    title: str = None,
    log_scale: bool = False,
):
    """Spaghetti plot of per-unit firing rates across conditions.

    Each unit is drawn as a thin line connecting its firing rate across
    conditions. A bold mean ± SEM trend line is overlaid.

    Parameters
    ----------
    fr_df : pd.DataFrame
        Output of :func:`~spine_np.analysis.compute_firing_rates`.
        Must contain columns: ``cluster_id``, ``condition``,
        ``firing_rate_hz``.
    condition_order : list, optional
        Order in which conditions appear on the x-axis.
        Defaults to the order they appear in the DataFrame.
    min_firing_rate : float
        Exclude units whose firing rate is below this threshold in ALL
        conditions (useful for filtering silent units). Default 0.0.
    unit_alpha : float
        Opacity of individual unit lines. Default 0.15.
    unit_color : str
        Colour of individual unit lines. Default grey.
    mean_color : str
        Colour of the mean ± SEM line. Default red.
    figsize : tuple
        Figure size. Default (7, 5).
    title : str, optional
        Plot title.
    log_scale : bool
        Use a log y-axis. Useful when firing rates span orders of
        magnitude. Default False.

    Returns
    -------
    fig, ax : matplotlib Figure and Axes
    """
    if condition_order is None:
        condition_order = list(fr_df['condition'].unique())

    # Filter to conditions in order list
    fr_df = fr_df[fr_df['condition'].isin(condition_order)].copy()

    # Pivot so rows = units, columns = conditions
    pivot = (
        fr_df.pivot_table(index='cluster_id', columns='condition',
                          values='firing_rate_hz', aggfunc='mean')
        .reindex(columns=condition_order)
    )

    # Drop units that are silent across every condition
    if min_firing_rate > 0:
        pivot = pivot[pivot.max(axis=1) >= min_firing_rate]

    x = np.arange(len(condition_order))

    fig, ax = plt.subplots(figsize=figsize)

    # --- Individual unit lines ---
    for _, row in pivot.iterrows():
        ax.plot(x, row.values, color=unit_color, alpha=unit_alpha,
                linewidth=0.8, zorder=1)

    # --- Mean ± SEM ---
    means = pivot.mean(axis=0)
    sems  = pivot.sem(axis=0)

    ax.plot(x, means.values, color=mean_color, linewidth=2.5,
            zorder=3, label='Mean')
    ax.fill_between(x,
                    means.values - sems.values,
                    means.values + sems.values,
                    color=mean_color, alpha=0.2, zorder=2, label='± SEM')

    # --- Formatting ---
    ax.set_xticks(x)
    ax.set_xticklabels(condition_order, fontsize=11)
    ax.set_ylabel("Firing rate (Hz)", fontsize=11)
    ax.set_xlim(-0.3, len(condition_order) - 0.7)

    if log_scale:
        ax.set_yscale('log')

    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.legend(fontsize=9, frameon=False)

    n_units = len(pivot)
    subtitle = f"n = {n_units} units"
    ax.set_title(f"{title}\n{subtitle}" if title else subtitle, fontsize=11)

    fig.tight_layout()
    plt.show()
    return fig, ax


def plot_firing_rates_violin(
    fr_df: pd.DataFrame,
    condition_order: list = None,
    min_firing_rate: float = 0.0,
    figsize: tuple = (7, 5),
    title: str = None,
):
    """Violin + box plot of firing rate distributions across conditions.

    Parameters
    ----------
    fr_df : pd.DataFrame
        Output of :func:`~spine_np.analysis.compute_firing_rates`.
    condition_order : list, optional
        Order of conditions on x-axis.
    min_firing_rate : float
        Exclude units silent across all conditions. Default 0.0.
    figsize : tuple
        Figure size. Default (7, 5).
    title : str, optional
        Plot title.

    Returns
    -------
    fig, ax
    """
    if condition_order is None:
        condition_order = list(fr_df['condition'].unique())

    pivot = (
        fr_df.pivot_table(index='cluster_id', columns='condition',
                          values='firing_rate_hz', aggfunc='mean')
        .reindex(columns=condition_order)
    )
    if min_firing_rate > 0:
        pivot = pivot[pivot.max(axis=1) >= min_firing_rate]

    data  = [pivot[c].dropna().values for c in condition_order]
    x     = np.arange(1, len(condition_order) + 1)
    color = '#5C6BC0'

    fig, ax = plt.subplots(figsize=figsize)

    # Violin
    parts = ax.violinplot(data, positions=x, showmeans=False,
                          showmedians=False, showextrema=False)
    for pc in parts['bodies']:
        pc.set_facecolor(color)
        pc.set_alpha(0.4)
        pc.set_edgecolor('none')

    # Narrow box on top of violin
    ax.boxplot(
        data, positions=x, widths=0.12, patch_artist=True,
        medianprops=dict(color='white', linewidth=2),
        boxprops=dict(facecolor=color, alpha=0.9),
        whiskerprops=dict(color=color),
        capprops=dict(color=color),
        flierprops=dict(marker='o', markersize=2, alpha=0.3,
                        markerfacecolor=color, markeredgecolor='none'),
    )

    ax.set_xticks(x)
    ax.set_xticklabels(condition_order, fontsize=11)
    ax.set_ylabel("Firing rate (Hz)", fontsize=11)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    n_units = len(pivot)
    subtitle = f"n = {n_units} units"
    ax.set_title(f"{title}\n{subtitle}" if title else subtitle, fontsize=11)

    fig.tight_layout()
    plt.show()
    return fig, ax


def plot_fold_change(
    fr_df: pd.DataFrame,
    baseline_condition: str,
    condition_order: list = None,
    change_threshold: float = 1.5,
    min_baseline_rate: float = 0.1,
    unit_alpha: float = 0.2,
    figsize: tuple = (7, 5),
    title: str = None,
):
    """Spaghetti plot of firing rate fold-change relative to baseline.

    Each unit is normalised to its baseline firing rate (baseline = 1).
    Lines are coloured by direction of maximum change:
    red = increased, blue = decreased, grey = unchanged.

    Parameters
    ----------
    fr_df : pd.DataFrame
        Output of :func:`~spine_np.analysis.compute_firing_rates`.
    baseline_condition : str
        Condition used as the reference (fold-change denominator).
    condition_order : list, optional
        Order of conditions on x-axis.
    change_threshold : float
        Fold-change needed to call a unit increased/decreased.
        Default 1.5 (≥1.5× or ≤1/1.5×).
    min_baseline_rate : float
        Exclude units with baseline firing rate below this (Hz) to avoid
        division-by-near-zero artefacts. Default 0.1 Hz.
    unit_alpha : float
        Opacity of individual unit lines. Default 0.2.
    figsize : tuple
        Figure size. Default (7, 5).
    title : str, optional
        Plot title.

    Returns
    -------
    fig, ax
    """
    if condition_order is None:
        condition_order = list(fr_df['condition'].unique())

    pivot = (
        fr_df.pivot_table(index='cluster_id', columns='condition',
                          values='firing_rate_hz', aggfunc='mean')
        .reindex(columns=condition_order)
        .dropna()
    )
    pivot = pivot[pivot[baseline_condition] >= min_baseline_rate]

    # Fold change relative to baseline
    fc = pivot.div(pivot[baseline_condition], axis=0)

    # Classify by maximum deviation in non-baseline conditions
    non_baseline = [c for c in condition_order if c != baseline_condition]
    increased = fc[non_baseline].max(axis=1) >= change_threshold
    decreased = fc[non_baseline].min(axis=1) <= 1.0 / change_threshold
    unchanged = ~(increased | decreased)

    palette = {
        'increased': ('#EF5350', 'Increased'),
        'decreased': ('#42A5F5', 'Decreased'),
        'unchanged': ('#BDBDBD', 'Unchanged'),
    }

    x   = np.arange(len(condition_order))
    fig, ax = plt.subplots(figsize=figsize)

    for key in ['unchanged', 'decreased', 'increased']:
        mask          = {'increased': increased, 'decreased': decreased,
                         'unchanged': unchanged}[key]
        color, label  = palette[key]
        sub           = fc[mask]
        if sub.empty:
            continue
        for _, row in sub.iterrows():
            ax.plot(x, row.values, color=color, alpha=unit_alpha,
                    linewidth=0.8, zorder=1)
        mean_fc = sub.mean()
        sem_fc  = sub.sem()
        ax.plot(x, mean_fc.values, color=color, linewidth=2.5,
                zorder=3, label=f"{label} (n={len(sub)})")
        ax.fill_between(x, mean_fc - sem_fc, mean_fc + sem_fc,
                        color=color, alpha=0.2, zorder=2)

    # Reference line at y=1 (no change from baseline)
    ax.axhline(1.0, color='black', linestyle='--', linewidth=1,
               alpha=0.5, zorder=0)

    ax.set_xticks(x)
    ax.set_xticklabels(condition_order, fontsize=11)
    ax.set_ylabel(f"Fold change vs {baseline_condition}", fontsize=11)
    ax.set_xlim(-0.3, len(condition_order) - 0.7)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.legend(fontsize=9, frameon=False)

    n_units = len(fc)
    subtitle = f"n = {n_units} units  |  threshold ×{change_threshold}"
    ax.set_title(f"{title}\n{subtitle}" if title else subtitle, fontsize=11)

    fig.tight_layout()
    plt.show()
    return fig, ax


def plot_firing_rate_heatmap(
    fr_df: pd.DataFrame,
    condition_order: list = None,
    min_firing_rate: float = 0.0,
    figsize: tuple = (6, 10),
    title: str = None,
):
    """Heatmap of z-scored firing rates, units sorted by shank then depth.

    Each row is one unit. Colour represents how that unit's firing rate
    deviates from its own mean across conditions (z-score), so colour
    reflects relative change rather than absolute rate.
    Shank boundaries are marked with horizontal lines.

    Parameters
    ----------
    fr_df : pd.DataFrame
        Output of :func:`~spine_np.analysis.compute_firing_rates`.
        Must contain 'shank' and 'depth' columns.
    condition_order : list, optional
        Order of conditions on x-axis.
    min_firing_rate : float
        Exclude units with max firing rate below this. Default 0.0.
    figsize : tuple
        Figure size. Default (6, 10).
    title : str, optional
        Plot title.

    Returns
    -------
    fig, ax
    """
    if condition_order is None:
        condition_order = list(fr_df['condition'].unique())

    meta = (
        fr_df[['cluster_id', 'shank', 'depth']]
        .drop_duplicates('cluster_id')
        .set_index('cluster_id')
    )
    pivot = (
        fr_df.pivot_table(index='cluster_id', columns='condition',
                          values='firing_rate_hz', aggfunc='mean')
        .reindex(columns=condition_order)
    )
    if min_firing_rate > 0:
        pivot = pivot[pivot.max(axis=1) >= min_firing_rate]

    # Sort by shank then depth (high depth = dorsal = top of heatmap)
    pivot = pivot.join(meta).sort_values(['shank', 'depth'], ascending=[True, False])
    shank_col = pivot.pop('shank').values
    pivot.pop('depth')

    # Z-score each unit across conditions
    z = pivot.sub(pivot.mean(axis=1), axis=0).div(
        pivot.std(axis=1).replace(0, 1), axis=0
    )

    fig, ax = plt.subplots(figsize=figsize)
    im = ax.imshow(z.values, aspect='auto', cmap='RdBu_r',
                   vmin=-2, vmax=2, interpolation='none')

    # Shank boundary lines + labels
    for i in range(1, len(shank_col)):
        if shank_col[i] != shank_col[i - 1]:
            ax.axhline(i - 0.5, color='black', linewidth=1.5, zorder=5)

    for shank in sorted(set(shank_col)):
        idx = np.where(shank_col == shank)[0]
        ax.text(len(condition_order) - 0.4, idx.mean(),
                f"Sh {int(shank)}", va='center', ha='left',
                fontsize=8, fontweight='bold', clip_on=False)

    ax.set_xticks(range(len(condition_order)))
    ax.set_xticklabels(condition_order, fontsize=11)
    ax.set_ylabel("Units  (shank → depth,  dorsal → ventral)", fontsize=10)
    ax.set_yticks([])

    cbar = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.12)
    cbar.set_label("Z-scored firing rate", fontsize=9)

    n_units = len(pivot)
    subtitle = f"n = {n_units} units"
    ax.set_title(f"{title}\n{subtitle}" if title else subtitle, fontsize=11)

    fig.tight_layout()
    plt.show()
    return fig, ax
