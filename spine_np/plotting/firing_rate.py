import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.lines import Line2D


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


# ===========================================================================
# Stratified helpers (private)
# ===========================================================================

def _pivot_fr(fr_df, condition_order, min_firing_rate=0.0):
    """Return a unit × condition pivot, filtered by min_firing_rate."""
    pivot = (
        fr_df.pivot_table(index='cluster_id', columns='condition',
                          values='firing_rate_hz', aggfunc='mean')
        .reindex(columns=condition_order)
    )
    if min_firing_rate > 0:
        pivot = pivot[pivot.max(axis=1) >= min_firing_rate]
    return pivot


def _assign_depth_sections(fr_df, n_sections=3):
    """Add a ``depth_section`` column, assigned per shank using quantile bins.

    Labels run from low depth to high depth:
    ``'ventral'`` (probe tip, depth ≈ 0) → ``'middle'`` → ``'dorsal'``
    (highest depth values on each shank).

    Parameters
    ----------
    fr_df : pd.DataFrame
        Must contain ``cluster_id``, ``shank``, ``depth``.
    n_sections : int
        Number of depth sections. Default 3.

    Returns
    -------
    pd.DataFrame
        Copy of *fr_df* with an extra ``depth_section`` column.
    """
    all_labels = ['ventral', 'middle', 'dorsal']
    labels = all_labels[:n_sections]
    fr_df = fr_df.copy()

    unit_depths = (
        fr_df[['cluster_id', 'shank', 'depth']]
        .drop_duplicates('cluster_id')
    )

    section_map = {}
    for shank, grp in unit_depths.groupby('shank'):
        try:
            cats = pd.qcut(grp['depth'], q=n_sections, labels=labels,
                           duplicates='drop')
        except ValueError:
            # Fewer unique depths than sections — fall back to equal-width bins
            n_bins = min(n_sections, grp['depth'].nunique())
            cats = pd.cut(grp['depth'], bins=n_bins, labels=labels[:n_bins])
        section_map.update(dict(zip(grp['cluster_id'], cats)))

    fr_df['depth_section'] = fr_df['cluster_id'].map(section_map)
    return fr_df


def _draw_spaghetti_on(ax, fr_df, condition_order, min_firing_rate=0.0,
                       unit_alpha=0.15, unit_color='#546E7A',
                       mean_color='#E53935', log_scale=False):
    """Draw a firing-rate spaghetti + mean±SEM on *ax*."""
    pivot = _pivot_fr(fr_df, condition_order, min_firing_rate)
    x = np.arange(len(condition_order))

    for _, row in pivot.iterrows():
        ax.plot(x, row.values, color=unit_color, alpha=unit_alpha, lw=0.8)

    if len(pivot):
        mean_fr = pivot.mean(axis=0)
        sem_fr  = pivot.sem(axis=0)
        ax.plot(x, mean_fr.values, color=mean_color, lw=2, zorder=5)
        ax.fill_between(x,
                        mean_fr.values - sem_fr.values,
                        mean_fr.values + sem_fr.values,
                        color=mean_color, alpha=0.25, zorder=4)

    ax.set_xticks(x)
    ax.set_xticklabels(condition_order, fontsize=7, rotation=25, ha='right')
    if log_scale:
        ax.set_yscale('log')
    ax.set_ylabel("Firing rate (Hz)", fontsize=8)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.set_title(f"n={len(pivot)}", fontsize=8, pad=2)


def _draw_violin_on(ax, fr_df, condition_order, min_firing_rate=0.0):
    """Draw a violin + narrow box plot on *ax*."""
    pivot  = _pivot_fr(fr_df, condition_order, min_firing_rate)
    data   = [pivot[c].dropna().values for c in condition_order]
    x      = np.arange(1, len(condition_order) + 1)
    color  = '#5C6BC0'

    valid_idx  = [i for i, d in enumerate(data) if len(d) > 1]
    valid_data = [data[i] for i in valid_idx]
    valid_x    = [x[i]    for i in valid_idx]

    if not valid_data:
        ax.text(0.5, 0.5, 'no data', ha='center', va='center',
                transform=ax.transAxes, fontsize=8)
        return

    vp = ax.violinplot(valid_data, positions=valid_x,
                       showmeans=False, showmedians=False, showextrema=False)
    for body in vp['bodies']:
        body.set_facecolor(color)
        body.set_alpha(0.45)
        body.set_edgecolor('none')

    ax.boxplot(valid_data, positions=valid_x, widths=0.12,
               patch_artist=True,
               boxprops=dict(facecolor=color, alpha=0.8),
               medianprops=dict(color='white', linewidth=2),
               whiskerprops=dict(linewidth=1),
               capprops=dict(linewidth=1),
               flierprops=dict(marker='.', markersize=3, alpha=0.5))

    ax.set_xticks(x)
    ax.set_xticklabels(condition_order, fontsize=7, rotation=25, ha='right')
    ax.set_ylabel("Firing rate (Hz)", fontsize=8)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.set_title(f"n={len(pivot)}", fontsize=8, pad=2)


def _draw_fold_change_on(ax, fr_df, condition_order, baseline_condition,
                         change_threshold=1.5, min_baseline_rate=0.1,
                         unit_alpha=0.2):
    """Draw a fold-change spaghetti on *ax*."""
    pivot = (
        fr_df.pivot_table(index='cluster_id', columns='condition',
                          values='firing_rate_hz', aggfunc='mean')
        .reindex(columns=condition_order)
    )
    if baseline_condition not in pivot.columns:
        ax.text(0.5, 0.5, 'no baseline', ha='center', va='center',
                transform=ax.transAxes, fontsize=8)
        return

    pivot = pivot[pivot[baseline_condition] >= min_baseline_rate]
    if pivot.empty:
        ax.text(0.5, 0.5, 'no data', ha='center', va='center',
                transform=ax.transAxes, fontsize=8)
        return

    fold = pivot.div(pivot[baseline_condition], axis=0)
    non_base = [c for c in condition_order if c != baseline_condition]

    if non_base:
        max_fold = fold[non_base].max(axis=1)
        min_fold = fold[non_base].min(axis=1)
        increased = max_fold[max_fold >= change_threshold].index
        decreased = min_fold[min_fold <= 1 / change_threshold].index
    else:
        increased = pd.Index([])
        decreased = pd.Index([])

    unchanged = fold.index.difference(increased.union(decreased))

    x = np.arange(len(condition_order))
    for color, ids in [('#EF5350', increased),
                       ('#BDBDBD', unchanged),
                       ('#42A5F5', decreased)]:
        for uid in ids:
            ax.plot(x, fold.loc[uid].values, color=color,
                    alpha=unit_alpha, lw=0.8)

    ax.axhline(1.0, color='black', linewidth=1, linestyle='--', zorder=5)
    ax.set_xticks(x)
    ax.set_xticklabels(condition_order, fontsize=7, rotation=25, ha='right')
    ax.set_ylabel("Fold change", fontsize=8)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.set_title(f"n={len(fold)}", fontsize=8, pad=2)


# Column order for depth-section subplots: dorsal (high depth) → ventral (tip)
_SECTION_ORDER = ['dorsal', 'middle', 'ventral']


def _stratified_figure(fr_df, draw_fn, condition_order, draw_kwargs,
                       stratify='shank', n_depth_sections=3,
                       panel_size=(3.8, 3.0), title=None):
    """Build a grid figure stratified by shank (and optionally depth section).

    Parameters
    ----------
    fr_df : pd.DataFrame
        Firing rate DataFrame from :func:`~spine_np.analysis.compute_firing_rates`.
    draw_fn : callable
        One of ``_draw_spaghetti_on``, ``_draw_violin_on``,
        ``_draw_fold_change_on``.  Signature:
        ``draw_fn(ax, fr_df, condition_order, **draw_kwargs)``.
    condition_order : list[str]
        Condition x-axis order.
    draw_kwargs : dict
        Extra keyword arguments forwarded to *draw_fn*.
    stratify : {'shank', 'shank_depth'}
        ``'shank'``       — one row per shank, single column.
        ``'shank_depth'`` — one row per shank, one column per depth section
        (left = dorsal, right = ventral/tip).
    n_depth_sections : int
        Number of depth sections when ``stratify='shank_depth'``. Default 3.
    panel_size : tuple
        ``(width, height)`` per panel in inches. Default ``(3.8, 3.0)``.
    title : str, optional
        Figure super-title.

    Returns
    -------
    fig, axes : matplotlib Figure and 2-D ndarray of Axes
    """
    shanks = sorted(fr_df['shank'].dropna().unique())
    n_rows = len(shanks)

    if stratify == 'shank':
        n_cols     = 1
        col_labels = [None]
    else:
        col_labels = _SECTION_ORDER[:n_depth_sections]
        n_cols     = len(col_labels)
        fr_df      = _assign_depth_sections(fr_df, n_depth_sections)

    fig, axes = plt.subplots(
        n_rows, n_cols,
        figsize=(panel_size[0] * n_cols, panel_size[1] * n_rows),
        squeeze=False,
    )

    for row_i, shank in enumerate(shanks):
        shank_df = fr_df[fr_df['shank'] == shank]

        for col_j, section in enumerate(col_labels):
            ax = axes[row_i, col_j]

            subset = (shank_df if section is None
                      else shank_df[shank_df['depth_section'] == section])

            draw_fn(ax, subset, condition_order, **draw_kwargs)

            # Prepend shank label to the y-axis on the leftmost column
            if col_j == 0:
                existing_ylabel = ax.get_ylabel()
                ax.set_ylabel(f"Sh {int(shank)}\n{existing_ylabel}", fontsize=8)

            # Section header on the top row
            if row_i == 0 and section is not None:
                existing_title = ax.get_title()
                sep = '\n' if existing_title else ''
                ax.set_title(f"{section.capitalize()}{sep}{existing_title}",
                             fontsize=9, fontweight='bold')

    if title:
        fig.suptitle(title, fontsize=12, fontweight='bold', y=1.01)

    fig.tight_layout()
    plt.show()
    return fig, axes


# ===========================================================================
# Stratified public functions
# ===========================================================================

def plot_firing_rates_by_shank(
    fr_df,
    condition_order=None,
    min_firing_rate=0.0,
    unit_alpha=0.15,
    unit_color='#546E7A',
    mean_color='#E53935',
    log_scale=False,
    panel_size=(3.8, 3.0),
    title=None,
):
    """Spaghetti firing-rate plot with one panel per shank.

    Parameters
    ----------
    fr_df : pd.DataFrame
        Output of :func:`~spine_np.analysis.compute_firing_rates`.
    condition_order : list, optional
        Condition x-axis order.
    min_firing_rate : float
        Exclude units whose maximum firing rate across conditions is below
        this value. Default 0.0.
    unit_alpha : float
        Opacity of individual unit traces. Default 0.15.
    unit_color : str
        Colour of individual unit traces. Default ``'#546E7A'``.
    mean_color : str
        Colour of the mean ± SEM overlay. Default ``'#E53935'``.
    log_scale : bool
        Use log y-axis. Default False.
    panel_size : tuple
        ``(width, height)`` per panel in inches.
    title : str, optional
        Figure super-title.

    Returns
    -------
    fig, axes
    """
    if condition_order is None:
        condition_order = list(fr_df['condition'].unique())
    return _stratified_figure(
        fr_df, _draw_spaghetti_on, condition_order,
        draw_kwargs=dict(min_firing_rate=min_firing_rate,
                         unit_alpha=unit_alpha, unit_color=unit_color,
                         mean_color=mean_color, log_scale=log_scale),
        stratify='shank', panel_size=panel_size, title=title,
    )


def plot_firing_rates_by_shank_depth(
    fr_df,
    condition_order=None,
    min_firing_rate=0.0,
    unit_alpha=0.15,
    unit_color='#546E7A',
    mean_color='#E53935',
    log_scale=False,
    n_depth_sections=3,
    panel_size=(3.8, 3.0),
    title=None,
):
    """Spaghetti firing-rate plot stratified by shank and depth section.

    Columns run dorsal → ventral (left to right). Rows are shanks.

    Parameters
    ----------
    fr_df : pd.DataFrame
        Output of :func:`~spine_np.analysis.compute_firing_rates`.
        Must contain a ``depth`` column.
    condition_order : list, optional
        Condition x-axis order.
    min_firing_rate : float
        Exclude units below this maximum firing rate. Default 0.0.
    unit_alpha : float
        Opacity of individual unit traces. Default 0.15.
    unit_color : str
        Colour of individual unit traces. Default ``'#546E7A'``.
    mean_color : str
        Colour of the mean ± SEM overlay. Default ``'#E53935'``.
    log_scale : bool
        Use log y-axis. Default False.
    n_depth_sections : int
        Number of depth bins (columns). Default 3.
    panel_size : tuple
        ``(width, height)`` per panel in inches.
    title : str, optional
        Figure super-title.

    Returns
    -------
    fig, axes
    """
    if condition_order is None:
        condition_order = list(fr_df['condition'].unique())
    return _stratified_figure(
        fr_df, _draw_spaghetti_on, condition_order,
        draw_kwargs=dict(min_firing_rate=min_firing_rate,
                         unit_alpha=unit_alpha, unit_color=unit_color,
                         mean_color=mean_color, log_scale=log_scale),
        stratify='shank_depth', n_depth_sections=n_depth_sections,
        panel_size=panel_size, title=title,
    )


def plot_firing_rates_violin_by_shank(
    fr_df,
    condition_order=None,
    min_firing_rate=0.0,
    panel_size=(3.8, 3.0),
    title=None,
):
    """Violin + box firing-rate plot with one panel per shank.

    Parameters
    ----------
    fr_df : pd.DataFrame
        Output of :func:`~spine_np.analysis.compute_firing_rates`.
    condition_order : list, optional
        Condition x-axis order.
    min_firing_rate : float
        Exclude units below this maximum firing rate. Default 0.0.
    panel_size : tuple
        ``(width, height)`` per panel in inches.
    title : str, optional
        Figure super-title.

    Returns
    -------
    fig, axes
    """
    if condition_order is None:
        condition_order = list(fr_df['condition'].unique())
    return _stratified_figure(
        fr_df, _draw_violin_on, condition_order,
        draw_kwargs=dict(min_firing_rate=min_firing_rate),
        stratify='shank', panel_size=panel_size, title=title,
    )


def plot_firing_rates_violin_by_shank_depth(
    fr_df,
    condition_order=None,
    min_firing_rate=0.0,
    n_depth_sections=3,
    panel_size=(3.8, 3.0),
    title=None,
):
    """Violin + box firing-rate plot stratified by shank and depth section.

    Parameters
    ----------
    fr_df : pd.DataFrame
        Output of :func:`~spine_np.analysis.compute_firing_rates`.
        Must contain a ``depth`` column.
    condition_order : list, optional
        Condition x-axis order.
    min_firing_rate : float
        Exclude units below this maximum firing rate. Default 0.0.
    n_depth_sections : int
        Number of depth bins (columns). Default 3.
    panel_size : tuple
        ``(width, height)`` per panel in inches.
    title : str, optional
        Figure super-title.

    Returns
    -------
    fig, axes
    """
    if condition_order is None:
        condition_order = list(fr_df['condition'].unique())
    return _stratified_figure(
        fr_df, _draw_violin_on, condition_order,
        draw_kwargs=dict(min_firing_rate=min_firing_rate),
        stratify='shank_depth', n_depth_sections=n_depth_sections,
        panel_size=panel_size, title=title,
    )


def plot_fold_change_by_shank(
    fr_df,
    baseline_condition,
    condition_order=None,
    change_threshold=1.5,
    min_baseline_rate=0.1,
    unit_alpha=0.2,
    panel_size=(3.8, 3.0),
    title=None,
):
    """Fold-change spaghetti plot with one panel per shank.

    Units whose firing rate increases ≥ *change_threshold* × baseline are
    drawn in red; those that decrease to ≤ 1/*change_threshold* × baseline
    are drawn in blue; the rest are grey.

    Parameters
    ----------
    fr_df : pd.DataFrame
        Output of :func:`~spine_np.analysis.compute_firing_rates`.
    baseline_condition : str
        Condition used as the fold-change denominator.
    condition_order : list, optional
        Condition x-axis order.
    change_threshold : float
        Multiplicative threshold for increased / decreased classification.
        Default 1.5.
    min_baseline_rate : float
        Exclude units with baseline firing rate below this. Default 0.1 Hz.
    unit_alpha : float
        Opacity of individual unit traces. Default 0.2.
    panel_size : tuple
        ``(width, height)`` per panel in inches.
    title : str, optional
        Figure super-title.

    Returns
    -------
    fig, axes
    """
    if condition_order is None:
        condition_order = list(fr_df['condition'].unique())
    return _stratified_figure(
        fr_df, _draw_fold_change_on, condition_order,
        draw_kwargs=dict(baseline_condition=baseline_condition,
                         change_threshold=change_threshold,
                         min_baseline_rate=min_baseline_rate,
                         unit_alpha=unit_alpha),
        stratify='shank', panel_size=panel_size, title=title,
    )


def plot_fold_change_by_shank_depth(
    fr_df,
    baseline_condition,
    condition_order=None,
    change_threshold=1.5,
    min_baseline_rate=0.1,
    unit_alpha=0.2,
    n_depth_sections=3,
    panel_size=(3.8, 3.0),
    title=None,
):
    """Fold-change spaghetti plot stratified by shank and depth section.

    Parameters
    ----------
    fr_df : pd.DataFrame
        Output of :func:`~spine_np.analysis.compute_firing_rates`.
        Must contain a ``depth`` column.
    baseline_condition : str
        Condition used as the fold-change denominator.
    condition_order : list, optional
        Condition x-axis order.
    change_threshold : float
        Multiplicative threshold for increased / decreased classification.
        Default 1.5.
    min_baseline_rate : float
        Exclude units with baseline firing rate below this. Default 0.1 Hz.
    unit_alpha : float
        Opacity of individual unit traces. Default 0.2.
    n_depth_sections : int
        Number of depth bins (columns). Default 3.
    panel_size : tuple
        ``(width, height)`` per panel in inches.
    title : str, optional
        Figure super-title.

    Returns
    -------
    fig, axes
    """
    if condition_order is None:
        condition_order = list(fr_df['condition'].unique())
    return _stratified_figure(
        fr_df, _draw_fold_change_on, condition_order,
        draw_kwargs=dict(baseline_condition=baseline_condition,
                         change_threshold=change_threshold,
                         min_baseline_rate=min_baseline_rate,
                         unit_alpha=unit_alpha),
        stratify='shank_depth', n_depth_sections=n_depth_sections,
        panel_size=panel_size, title=title,
    )


# ===========================================================================
# Response matrix plots
# ===========================================================================

# Canonical category orders and display colours
_INJURY_ORDER = ['decreased', 'unchanged', 'increased']
_DRUG_ORDER   = ['recovered', 'partial', 'unchanged', 'further_changed']

_RESPONSE_COLORS = {
    # injury colours (used in probe plots)
    'decreased':       '#42A5F5',   # blue
    'unchanged':       '#BDBDBD',   # grey
    'increased':       '#EF5350',   # red
    'newly_active':    '#AB47BC',   # purple
    'silent_both':     '#78909C',   # slate
    # drug colours (used in probe plots)
    'recovered':       '#66BB6A',   # green
    'partial':         '#FFA726',   # amber
    'further_changed': '#EF5350',   # red
    # 'unchanged' shared above
}


def plot_response_matrix(
    response_df,
    figsize=(11, 4),
    cmap='Blues',
    title=None,
):
    """Injury × drug response matrix, row-normalised to percentages.

    Layout
    ------
    **Left** — Heatmap where each row sums to 100 %.  Cell colour encodes
    the within-row percentage so you can immediately compare drug outcomes
    across injury classes regardless of how many units are in each row.
    Each cell is annotated with ``"XX %"`` (bold) and ``"n = YY"`` in a
    smaller font below.

    **Middle** — Horizontal bar chart showing the raw unit count per injury
    category, coloured by category.  Preserves absolute scale that the
    row-normalised heatmap removes.

    **Right** — Counts for near-zero-baseline units (``newly_active`` /
    ``silent_both``) that are excluded from the main matrix.

    Parameters
    ----------
    response_df : pd.DataFrame
        Output of :func:`~spine_np.analysis.classify_unit_responses`.
    figsize : tuple
        Figure size. Default ``(11, 4)``.
    cmap : str
        Sequential colormap for row-normalised percentages. Default ``'Blues'``.
    title : str, optional
        Figure super-title.

    Returns
    -------
    fig, (ax_heat, ax_n, ax_side)
    """
    classifiable = response_df[
        ~response_df['injury_response'].isin(['newly_active', 'silent_both', 'no_data'])
    ]
    special = response_df[
        response_df['injury_response'].isin(['newly_active', 'silent_both'])
    ]

    inj_present = [c for c in _INJURY_ORDER
                   if c in classifiable['injury_response'].values]
    drg_present = [c for c in _DRUG_ORDER
                   if c in classifiable['drug_response'].values]

    # Raw counts
    cross = (
        pd.crosstab(classifiable['injury_response'],
                    classifiable['drug_response'])
        .reindex(index=inj_present, columns=drg_present, fill_value=0)
    )

    # Row-normalised percentages (0–100)
    row_totals = cross.sum(axis=1)
    pct = cross.div(row_totals, axis=0) * 100

    n_rows  = len(inj_present)
    n_cols  = len(drg_present)
    n_class = len(classifiable)

    fig, axes = plt.subplots(
        1, 3,
        figsize=figsize,
        gridspec_kw={'width_ratios': [n_cols * 1.4, 1.6, 1.2]},
    )
    ax_heat, ax_n, ax_side = axes

    # ── Heatmap (row-normalised) ──────────────────────────────────────────
    im = ax_heat.imshow(pct.values, cmap=cmap, aspect='auto',
                        vmin=0, vmax=100, interpolation='none')

    for r, inj in enumerate(inj_present):
        for c, drg in enumerate(drg_present):
            p   = pct.loc[inj, drg]
            n   = int(cross.loc[inj, drg])
            txt_color = 'white' if p > 58 else '#212121'
            # Percentage — large and bold
            ax_heat.text(c, r - 0.12, f"{p:.0f}%",
                         ha='center', va='center',
                         fontsize=11, color=txt_color, fontweight='bold')
            # Raw n — smaller, below
            ax_heat.text(c, r + 0.22, f"n = {n}",
                         ha='center', va='center',
                         fontsize=7.5, color=txt_color)

    # Grid lines between cells
    for r in range(n_rows - 1):
        ax_heat.axhline(r + 0.5, color='white', linewidth=1.5)
    for c in range(n_cols - 1):
        ax_heat.axvline(c + 0.5, color='white', linewidth=1.5)

    ax_heat.set_xticks(range(n_cols))
    ax_heat.set_xticklabels(
        [d.replace('_', '\n') for d in drg_present],
        fontsize=9,
    )
    ax_heat.set_yticks(range(n_rows))
    ax_heat.set_yticklabels(inj_present, fontsize=10)
    ax_heat.set_xlabel("Drug response  (post_drug vs. baseline)", fontsize=10)
    ax_heat.set_ylabel("Injury response\n(post_injury vs. baseline)", fontsize=10)
    ax_heat.tick_params(length=0)

    cbar = fig.colorbar(im, ax=ax_heat, fraction=0.035, pad=0.02)
    cbar.set_label("Row  %", fontsize=8)
    cbar.ax.tick_params(labelsize=7)

    n_label = f"n = {n_class} classifiable units   |   fold threshold = 1.5×"
    ax_heat.set_title(
        f"{title}\n{n_label}" if title else n_label,
        fontsize=9, pad=6,
    )

    # ── Right marginal: raw n per injury category ─────────────────────────
    bar_colors = [_RESPONSE_COLORS.get(c, '#9E9E9E') for c in inj_present]
    y_pos = list(range(n_rows))

    bars = ax_n.barh(y_pos, row_totals.values,
                     color=bar_colors, edgecolor='white', height=0.55)

    for bar, val in zip(bars, row_totals.values):
        ax_n.text(
            bar.get_width() + row_totals.max() * 0.04,
            bar.get_y() + bar.get_height() / 2,
            str(int(val)),
            va='center', ha='left', fontsize=9, fontweight='bold',
        )

    ax_n.set_ylim(-0.5, n_rows - 0.5)
    ax_n.invert_yaxis()                       # row 0 at top, matching heatmap
    ax_n.set_xlim(0, row_totals.max() * 1.35)
    ax_n.set_yticks([])
    ax_n.set_xlabel("n units", fontsize=9)
    ax_n.set_title("Total per\ninjury class", fontsize=9)
    ax_n.spines['top'].set_visible(False)
    ax_n.spines['right'].set_visible(False)
    ax_n.spines['left'].set_visible(False)
    ax_n.tick_params(left=False)

    # ── Sidebar: near-zero baseline units ─────────────────────────────────
    special_counts = (
        special['injury_response']
        .value_counts()
        .reindex(['newly_active', 'silent_both'], fill_value=0)
    )
    side_colors = [_RESPONSE_COLORS['newly_active'],
                   _RESPONSE_COLORS['silent_both']]
    side_labels = ['newly\nactive', 'silent\nboth']

    sbars = ax_side.barh(side_labels, special_counts.values,
                         color=side_colors, edgecolor='white', height=0.45)
    for bar, val in zip(sbars, special_counts.values):
        ax_side.text(
            bar.get_width() + special_counts.max() * 0.06,
            bar.get_y() + bar.get_height() / 2,
            str(int(val)),
            va='center', ha='left', fontsize=9, fontweight='bold',
        )

    ax_side.set_xlim(0, special_counts.max() * 1.45 + 1)
    ax_side.set_xlabel("n units", fontsize=9)
    ax_side.set_title("Near-zero\nbaseline", fontsize=9)
    ax_side.spines['top'].set_visible(False)
    ax_side.spines['right'].set_visible(False)
    ax_side.spines['left'].set_visible(False)
    ax_side.tick_params(left=False)

    if title:
        fig.suptitle(title, fontsize=12, fontweight='bold', y=1.03)

    fig.tight_layout()
    plt.show()
    return fig, (ax_heat, ax_n, ax_side)


def plot_injury_summary(
    response_df,
    figsize=(6, 3.5),
    title=None,
):
    """Plot 1 — How did injury affect the population?

    Horizontal bar chart showing the proportion of *all* units in each
    injury response category.  Bars are coloured by category and annotated
    with percentage and raw count.

    Parameters
    ----------
    response_df : pd.DataFrame
        Output of :func:`~spine_np.analysis.classify_unit_responses`.
    figsize : tuple
        Figure size. Default ``(6, 3.5)``.
    title : str, optional
        Plot title.

    Returns
    -------
    fig, ax
    """
    order = ['decreased', 'unchanged', 'increased', 'newly_active', 'silent_both']
    labels = ['Decreased', 'Unchanged', 'Increased', 'Newly active', 'Silent both']
    colors = [_RESPONSE_COLORS.get(c, '#9E9E9E') for c in order]

    counts = (
        response_df['injury_response']
        .value_counts()
        .reindex(order, fill_value=0)
    )
    n_total = len(response_df)
    pct = 100 * counts / n_total

    fig, ax = plt.subplots(figsize=figsize)
    y_pos = range(len(order))

    bars = ax.barh(y_pos, pct.values, color=colors,
                   edgecolor='white', height=0.58)

    max_pct = pct.max()
    for bar, n, p in zip(bars, counts.values, pct.values):
        ax.text(
            bar.get_width() + max_pct * 0.02,
            bar.get_y() + bar.get_height() / 2,
            f"{p:.0f}%  (n = {n})",
            va='center', ha='left', fontsize=9,
        )

    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=10)
    ax.set_xlabel("% of all units", fontsize=10)
    ax.set_xlim(0, 100)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.tick_params(left=False)

    subtitle = f"n = {n_total} total units"
    ax.set_title(
        f"{title}\n{subtitle}" if title else subtitle,
        fontsize=10, pad=6,
    )

    fig.tight_layout()
    plt.show()
    return fig, ax


def plot_drug_effect_summary(
    response_df,
    figsize=(8, 4),
    title=None,
):
    """Plot 2 — What did the drug do to injury-responsive units?

    Takes only units that *responded* to injury (``decreased`` or
    ``increased``) and shows the drug response breakdown in two side-by-side
    panels — one per injury class.  Bars are coloured by drug outcome and
    annotated with percentage and raw count.

    Parameters
    ----------
    response_df : pd.DataFrame
        Output of :func:`~spine_np.analysis.classify_unit_responses`.
    figsize : tuple
        Figure size. Default ``(8, 4)``.
    title : str, optional
        Figure super-title.

    Returns
    -------
    fig, axes
    """
    drug_order  = ['recovered', 'partial', 'unchanged', 'further_changed']
    drug_colors = {
        'recovered':       '#66BB6A',
        'partial':         '#FFA726',
        'unchanged':       '#BDBDBD',
        'further_changed': '#EF5350',
    }

    # "Further changed" means opposite directions depending on injury class
    further_label = {
        'decreased': 'Further decreased',
        'increased': 'Further increased',
    }

    injury_groups = ['decreased', 'increased']
    panel_titles  = ['Decreased with injury', 'Increased with injury']

    fig, axes = plt.subplots(1, 2, figsize=figsize)

    for ax, inj_cat, panel_title in zip(axes, injury_groups, panel_titles):
        subset  = response_df[response_df['injury_response'] == inj_cat]
        n_group = len(subset)

        counts = (
            subset['drug_response']
            .value_counts()
            .reindex(drug_order, fill_value=0)
        )
        pct = 100 * counts / n_group if n_group else counts * 0.0

        colors = [drug_colors[c] for c in drug_order]
        y_pos  = range(len(drug_order))

        bars = ax.barh(y_pos, pct.values, color=colors,
                       edgecolor='white', height=0.58)

        max_pct = pct.max() if pct.max() > 0 else 1
        for bar, n, p in zip(bars, counts.values, pct.values):
            ax.text(
                bar.get_width() + max_pct * 0.02,
                bar.get_y() + bar.get_height() / 2,
                f"{p:.0f}%  (n = {n})",
                va='center', ha='left', fontsize=9,
            )

        panel_labels = ['Recovered', 'Partial', 'Unchanged',
                        further_label[inj_cat]]
        ax.set_yticks(y_pos)
        ax.set_yticklabels(panel_labels, fontsize=9)
        ax.set_xlabel("% within group", fontsize=9)
        ax.set_xlim(0, 100)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.tick_params(left=False)
        ax.set_title(f"{panel_title}\nn = {n_group}", fontsize=10,
                     fontweight='bold', pad=6)

    if title:
        fig.suptitle(title, fontsize=12, fontweight='bold', y=1.02)

    fig.tight_layout()
    plt.show()
    return fig, axes


# ---------------------------------------------------------------------------
# Depth-resolved drug effect helpers
# ---------------------------------------------------------------------------

def _wilson_ci(k, n, z=1.96):
    """Wilson score confidence interval for a proportion.

    Parameters
    ----------
    k : int or array-like
        Number of successes.
    n : int or array-like
        Total trials.
    z : float
        Z-score for the desired confidence level (default 1.96 → 95 % CI).

    Returns
    -------
    lo, hi : ndarray
        Lower and upper bounds of the CI, clipped to [0, 1].
    """
    k = np.asarray(k, dtype=float)
    n = np.asarray(n, dtype=float)
    p = np.where(n > 0, k / n, np.nan)
    denom = 1 + z**2 / n
    centre = (p + z**2 / (2 * n)) / denom
    margin = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    lo = np.clip(centre - margin, 0, 1)
    hi = np.clip(centre + margin, 0, 1)
    return lo, hi


def _depth_window_stats(
    units,
    depth_col,
    response_col,
    window_centers,
    half_window,
    helped_cats,
    worsened_cats,
    min_n=5,
):
    """Compute sliding-window proportions and Wilson CIs along depth.

    Parameters
    ----------
    units : pd.DataFrame
        Rows are individual units.  Must contain *depth_col* and *response_col*.
    depth_col : str
        Column name for unit depth (µm).
    response_col : str
        Column name for response category string.
    window_centers : array-like
        Centre positions (µm) of each window.
    half_window : float
        Half-width of the sliding window in µm.
    helped_cats : list[str]
        Drug response categories counted as "helped" (green line).
    worsened_cats : list[str]
        Drug response categories counted as "worsened" (red line).
    min_n : int
        Minimum units in window to report (below this → NaN).

    Returns
    -------
    pd.DataFrame
        Columns: ``center``, ``n``, ``helped_prop``, ``helped_lo``,
        ``helped_hi``, ``worsened_prop``, ``worsened_lo``, ``worsened_hi``,
        ``reliable`` (bool — n ≥ min_n).
    """
    rows = []
    depths = units[depth_col].values
    responses = units[response_col].values

    for c in window_centers:
        mask = (depths >= c - half_window) & (depths <= c + half_window)
        n = mask.sum()
        if n == 0:
            rows.append({'center': c, 'n': 0,
                         'helped_prop': np.nan, 'helped_lo': np.nan, 'helped_hi': np.nan,
                         'worsened_prop': np.nan, 'worsened_lo': np.nan, 'worsened_hi': np.nan,
                         'reliable': False})
            continue

        win_resp = responses[mask]
        k_helped   = np.isin(win_resp, helped_cats).sum()
        k_worsened = np.isin(win_resp, worsened_cats).sum()

        h_lo, h_hi = _wilson_ci(k_helped, n)
        w_lo, w_hi = _wilson_ci(k_worsened, n)

        rows.append({
            'center':        c,
            'n':             n,
            'helped_prop':   k_helped   / n,
            'helped_lo':     float(h_lo),
            'helped_hi':     float(h_hi),
            'worsened_prop': k_worsened / n,
            'worsened_lo':   float(w_lo),
            'worsened_hi':   float(w_hi),
            'reliable':      n >= min_n,
        })

    return pd.DataFrame(rows)


def plot_depth_drug_effect(
    response_df,
    depth_col='depth',
    window=150,
    step=50,
    min_n=5,
    depth_range=(0, 720),
    laminar_zones=None,
    per_shank=True,
    figsize=(9, 7),
    title=None,
):
    """Depth-resolved drug effect: proportion helped / worsened vs. depth.

    Two side-by-side panels sharing a common y-axis:

    * **Panel A** — units that *decreased* with injury (over-inhibited).
    * **Panel B** — units that *increased* with injury (over-excited).

    Each panel shows:

    * Solid **green** line — proportion of units whose drug response is
      ``recovered`` or ``partial`` ("drug helped").
    * Solid **red** line — proportion whose response is ``further_changed``
      ("drug worsened the state").
    * Shaded CI bands around each line (Wilson score, 95 %).
    * Thin faded per-shank traces behind the shank-averaged solid line.
    * Vertical dashed line at *x* = 0.5.
    * Rug ticks at the left edge showing individual unit depths.
    * Horizontal laminar zone labels on the far left.

    Parameters
    ----------
    response_df : pd.DataFrame
        Output of :func:`~spine_np.analysis.classify_unit_responses`.
        Must contain ``injury_response``, ``drug_response``, *depth_col*,
        and (if *per_shank* is True) ``shank``.
    depth_col : str
        Column with unit depth in µm.  Default ``'depth'``.
    window : float
        Sliding-window full-width in µm.  Default 150.
    step : float
        Step size between window centres in µm.  Default 50.
    min_n : int
        Minimum units per window for a solid (reliable) line segment.
        Windows below this are shown dashed.  Default 5.
    depth_range : tuple[float, float]
        ``(min_depth, max_depth)`` in µm.  Default ``(0, 720)``.
    laminar_zones : list[tuple] or None
        List of ``(label, y_bottom, y_top)`` tuples for laminar annotations.
        If None, defaults to::

            [('Superficial', 600, 720),
             ('Intermediate', 300, 600),
             ('Deep', 0, 300)]
    per_shank : bool
        If True, draw thin per-shank traces behind the overall average.
        Default True.
    figsize : tuple
        Figure size.  Default ``(9, 7)``.
    title : str or None
        Optional figure suptitle.

    Returns
    -------
    fig, axes : matplotlib Figure and array of Axes.
    """
    import matplotlib.pyplot as plt
    import matplotlib.ticker as mticker

    if laminar_zones is None:
        laminar_zones = [
            ('Superficial', 600, 720),
            ('Intermediate', 300, 600),
            ('Deep',          0, 300),
        ]

    helped_cats   = ['recovered', 'partial']
    worsened_cats = ['further_changed']
    injury_panels = [
        ('decreased', 'Decreased with Injury'),
        ('increased', 'Increased with Injury'),
    ]

    y_min, y_max  = depth_range
    half_w        = window / 2.0
    centers       = np.arange(y_min + half_w, y_max - half_w + step, step)

    _green  = '#66BB6A'
    _red    = '#EF5350'
    _green_ci = '#A5D6A7'
    _red_ci   = '#FFCDD2'

    fig, axes = plt.subplots(
        1, 2,
        figsize=figsize,
        sharey=True,
    )
    fig.subplots_adjust(wspace=0.08)

    for ax, (inj_cat, panel_title) in zip(axes, injury_panels):

        # ── Units in this injury-response category ───────────────────────
        pool = response_df[
            (response_df['injury_response'] == inj_cat) &
            (response_df['drug_response'] != 'not_classifiable')
        ].copy()

        # ── Per-shank traces ─────────────────────────────────────────────
        if per_shank and 'shank' in pool.columns and len(pool) > 0:
            shanks = sorted(pool['shank'].unique())
            for shk in shanks:
                shk_units = pool[pool['shank'] == shk]
                stats = _depth_window_stats(
                    shk_units, depth_col, 'drug_response',
                    centers, half_w, helped_cats, worsened_cats, min_n,
                )
                for prop_col, color in [('helped_prop', _green),
                                         ('worsened_prop', _red)]:
                    rel = stats[stats['reliable']]
                    if len(rel):
                        ax.plot(rel[prop_col], rel['center'],
                                color=color, alpha=0.25, lw=1.0,
                                zorder=2)

        # ── Overall (all shanks pooled) stats ────────────────────────────
        stats = _depth_window_stats(
            pool, depth_col, 'drug_response',
            centers, half_w, helped_cats, worsened_cats, min_n,
        )

        # Split reliable vs. unreliable for each line
        for prop_col, lo_col, hi_col, color, ci_color in [
            ('helped_prop',   'helped_lo',   'helped_hi',   _green, _green_ci),
            ('worsened_prop', 'worsened_lo', 'worsened_hi', _red,   _red_ci),
        ]:
            rel  = stats[stats['reliable']]
            unrel = stats[~stats['reliable'] & stats[prop_col].notna()]

            # CI band (reliable only)
            if len(rel) > 1:
                ax.fill_betweenx(
                    rel['center'],
                    rel[lo_col], rel[hi_col],
                    color=ci_color, alpha=0.4, zorder=3,
                )

            # Solid line — reliable segments
            if len(rel) > 0:
                ax.plot(rel[prop_col], rel['center'],
                        color=color, lw=2.0, zorder=4)

            # Dashed line — unreliable segments (n < min_n)
            if len(unrel) > 0:
                ax.plot(unrel[prop_col], unrel['center'],
                        color=color, lw=1.5, ls='--', alpha=0.55, zorder=4)

        # ── Rug plot — individual unit depths ────────────────────────────
        if len(pool) > 0:
            depths_rug = pool[depth_col].dropna().values
            ax.scatter(
                np.full(len(depths_rug), -0.03),
                depths_rug,
                marker='|', s=18, lw=0.7,
                color='#546E7A', alpha=0.4, zorder=1,
                clip_on=False,
            )

        # ── Reference line ───────────────────────────────────────────────
        ax.axvline(0.5, color='#B0BEC5', lw=1.0, ls='--', zorder=1)

        # ── Axes formatting ───────────────────────────────────────────────
        ax.set_xlim(-0.05, 1.05)
        ax.set_ylim(y_min, y_max)
        ax.xaxis.set_major_formatter(mticker.PercentFormatter(xmax=1, decimals=0))
        ax.set_xlabel('Proportion of units', fontsize=9)
        ax.set_title(panel_title, fontsize=10, fontweight='bold', pad=6)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        n_pool = len(pool)
        ax.text(0.97, 0.02, f'n = {n_pool}',
                transform=ax.transAxes,
                ha='right', va='bottom', fontsize=8, color='#616161')

    # ── Y-axis label (left panel only) ───────────────────────────────────
    axes[0].set_ylabel('Depth from tip (µm)', fontsize=9)

    # ── Laminar zone annotations (far left of left panel) ────────────────
    for label, y_bot, y_top in laminar_zones:
        mid = (y_bot + y_top) / 2
        axes[0].annotate(
            label,
            xy=(-0.22, mid),
            xycoords=('axes fraction', 'data'),
            ha='center', va='center',
            fontsize=7.5, color='#616161',
            rotation=90,
            annotation_clip=False,
        )
        # Bracket line
        for y_edge in (y_bot, y_top):
            axes[0].annotate(
                '',
                xy=(-0.19, y_edge),
                xycoords=('axes fraction', 'data'),
                xytext=(-0.16, y_edge),
                textcoords=('axes fraction', 'data'),
                arrowprops=dict(arrowstyle='-', color='#9E9E9E', lw=0.8),
                annotation_clip=False,
            )
        axes[0].annotate(
            '',
            xy=(-0.19, y_bot),
            xycoords=('axes fraction', 'data'),
            xytext=(-0.19, y_top),
            textcoords=('axes fraction', 'data'),
            arrowprops=dict(arrowstyle='-', color='#9E9E9E', lw=0.8),
            annotation_clip=False,
        )

    # ── Shared legend at bottom centre ───────────────────────────────────
    legend_elements = [
        mpatches.Patch(facecolor=_green,  label='Recovered / Partial'),
        mpatches.Patch(facecolor=_red,    label='Further changed'),
    ]
    fig.legend(
        handles=legend_elements,
        loc='lower center',
        bbox_to_anchor=(0.5, -0.04),
        ncol=2,
        fontsize=9,
        frameon=False,
    )
    fig.subplots_adjust(bottom=0.12)

    if title:
        fig.suptitle(title, fontsize=12, fontweight='bold', y=1.02)

    plt.tight_layout(rect=[0, 0.08, 1, 1])
    plt.show()
    return fig, axes


# ---------------------------------------------------------------------------


def plot_response_on_probe(
    response_df,
    color_by='injury_response',
    channel_map=None,
    connected_only=True,
    dot_scale=40.0,
    shank_padding=10,
    figsize=(7, 11),
    title=None,
):
    """Plot unit response categories on a schematic of all shanks.

    Matches the style of :func:`~spine_np.probe.plot_unit_locations`:
    each shank is drawn as a rounded rectangle, units appear as dots at
    their recorded depth, and dot size scales with the number of units
    sharing that depth.  Dots are coloured by response category using the
    palette in ``_RESPONSE_COLORS``.

    Parameters
    ----------
    response_df : pd.DataFrame
        Output of :func:`~spine_np.analysis.classify_unit_responses`.
        Must contain ``shank`` and ``depth`` columns.
    color_by : {'injury_response', 'drug_response'}
        Which response label to colour by. Default ``'injury_response'``.
    channel_map : ChannelMapLoader, optional
        Used to derive real shank geometry (x range, y range).  If omitted
        shanks are drawn schematically at 250 µm spacing.
    connected_only : bool
        Use only connected channels when reading *channel_map*. Default True.
    dot_scale : float
        Base dot area.  Actual size = ``dot_scale × n_units_at_depth``.
        Default 40.
    shank_padding : int
        µm of padding added around electrode extents for the shank rectangle.
        Default 10.
    figsize : tuple
        Figure size. Default ``(7, 8)``.
    title : str, optional
        Figure title.

    Returns
    -------
    fig, ax
    """
    shanks = sorted(response_df['shank'].dropna().unique())

    # Canonical legend order per colour_by mode
    if color_by == 'injury_response':
        legend_order = ['decreased', 'unchanged', 'increased',
                        'newly_active', 'silent_both']
    else:
        legend_order = ['recovered', 'partial', 'unchanged',
                        'further_changed', 'not_classifiable']

    # --- Shank geometry ---
    if channel_map is not None:
        chan_df = (channel_map.get_connected()
                  if connected_only else channel_map.df)

    shank_geom = {}
    for i, shank in enumerate(shanks):
        if channel_map is not None:
            sc = chan_df[chan_df['shank'] == shank]
            if not sc.empty:
                shank_geom[shank] = dict(
                    x_min    = sc['x_coord'].min() - shank_padding,
                    x_max    = sc['x_coord'].max() + shank_padding,
                    y_min    = sc['y_coord'].min() - shank_padding,
                    y_max    = sc['y_coord'].max() + shank_padding,
                )
                continue
        # Fallback: schematic at 250 µm spacing, 50 µm wide
        d_max = response_df['depth'].max()
        shank_geom[shank] = dict(
            x_min = i * 250 - 25,
            x_max = i * 250 + 25,
            y_min = -shank_padding,
            y_max = d_max + shank_padding,
        )

    fig, ax = plt.subplots(figsize=figsize)
    legend_handles = {}

    for shank in shanks:
        g        = shank_geom[shank]
        x_centre = (g['x_min'] + g['x_max']) / 2

        # Shank rectangle
        rect = mpatches.FancyBboxPatch(
            (g['x_min'], g['y_min']),
            g['x_max'] - g['x_min'],
            g['y_max'] - g['y_min'],
            boxstyle='round,pad=2', linewidth=1,
            edgecolor='#BDBDBD', facecolor='#F5F5F5', zorder=1,
        )
        ax.add_patch(rect)

        shank_units = response_df[response_df['shank'] == shank].copy()
        if shank_units.empty:
            continue

        # Scale dot by units of the same category at the same depth.
        # Grouping by both depth and response category means each dot's
        # size honestly reflects how many units of that specific response
        # type sit at that position — not the total across all categories.
        cat_depth_counts = (
            shank_units.groupby(['depth', color_by]).size()
            .rename('_count').reset_index()
        )
        shank_units = shank_units.merge(cat_depth_counts,
                                        on=['depth', color_by], how='left')

        # Draw least-important categories first so priority categories
        # land on top.  'decreased' leads injury plots; 'recovered' leads
        # drug plots.
        _draw_order = {
            'injury_response': ['silent_both', 'newly_active',
                                'unchanged', 'increased', 'decreased'],
            'drug_response':   ['not_classifiable', 'further_changed',
                                'unchanged', 'partial', 'recovered'],
        }
        present = shank_units[color_by].dropna().unique()
        ordered_cats = [c for c in _draw_order.get(color_by, []) if c in present]
        # Append any unexpected categories at the back
        ordered_cats += [c for c in present if c not in ordered_cats]

        for cat in ordered_cats:
            grp   = shank_units[shank_units[color_by] == cat]
            color = _RESPONSE_COLORS.get(cat, '#9E9E9E')
            sc = ax.scatter(
                np.full(len(grp), x_centre),
                grp['depth'],
                s=grp['_count'] * dot_scale,
                c=color, zorder=3, alpha=0.85,
                edgecolors='white', linewidths=0.4,
            )
            if cat not in legend_handles:
                legend_handles[cat] = sc

        # Shank label above rectangle
        ax.text(x_centre, g['y_max'] + 15, f"Shank {int(shank)}",
                ha='center', va='bottom', fontsize=10, fontweight='bold')

    # Ordered legend
    ordered_handles = [(cat, legend_handles[cat])
                       for cat in legend_order
                       if cat in legend_handles]
    if ordered_handles:
        ax.legend(
            [h for _, h in ordered_handles],
            [c for c, _ in ordered_handles],
            fontsize=9, frameon=False,
            loc='lower center',
            bbox_to_anchor=(0.5, -0.06),
            ncol=len(ordered_handles),
        )

    ax.set_ylabel("Depth (µm)", fontsize=11)
    ax.set_xticks([])
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['bottom'].set_visible(False)

    _default_titles = {
        'injury_response': 'Injury Response',
        'drug_response':   'Drug Response',
    }
    ax.set_title(
        title or _default_titles.get(color_by, color_by.replace('_', ' ').title()),
        fontsize=12, fontweight='bold', pad=10,
    )

    ax.autoscale()
    fig.tight_layout()
    fig.subplots_adjust(bottom=0.12)   # room for the bottom-centre legend
    plt.show()
    return fig, ax


# ===========================================================================
# Diagnostic: firing-rate landscape
# ===========================================================================

def plot_fr_landscape(
    fr_df,
    baseline_condition='baseline',
    condition_order=None,
    min_baseline_rate=None,
    fold_thresholds=(1.5, 3.0, 10.0),
    figsize=(16, 5),
    title=None,
):
    """Diagnostic plot for selecting a firing-rate cutoff before classification.

    Three panels
    ------------
    **Left** — Log-scale histogram of firing rates, one trace per condition.
    Reveals the distribution shape and the near-zero cluster.

    **Middle / Right** — Log-log scatter of baseline (x) vs. each non-baseline
    condition (y).  Fold-change guide lines let you see visually how many units
    sit in each fold-change zone, and how the near-zero cluster (grey dots)
    would pollute that classification without a cutoff.

    Also prints a cutoff sensitivity table to the console: for a range of
    candidate thresholds, how many units would be excluded vs. retained.

    Parameters
    ----------
    fr_df : pd.DataFrame
        Output of :func:`~spine_np.analysis.compute_firing_rates`.
    baseline_condition : str
        Name of the baseline condition. Default ``'baseline'``.
    condition_order : list, optional
        Conditions to include in order. Defaults to all unique conditions.
        Baseline should be first.
    min_baseline_rate : float, optional
        Preview a candidate cutoff — draws a vertical reference line at this
        value on all panels.
    fold_thresholds : tuple
        Fold-change magnitudes for guide lines on the scatter panels.
        Default ``(1.5, 3.0, 10.0)``.
    figsize : tuple
        Figure size. Default ``(16, 5)``.
    title : str, optional
        Figure super-title.

    Returns
    -------
    fig, axes
    """
    if condition_order is None:
        condition_order = list(fr_df['condition'].unique())

    non_baseline = [c for c in condition_order if c != baseline_condition]
    n_scatter    = min(len(non_baseline), 2)   # show at most 2 scatter panels
    n_panels     = 1 + n_scatter

    # --- Unit × condition pivot ---
    pivot = (
        fr_df.pivot_table(index='cluster_id', columns='condition',
                          values='firing_rate_hz', aggfunc='mean')
        .reindex(columns=condition_order)
    )
    baseline_rates = pivot[baseline_condition].dropna()
    n_total = len(baseline_rates)

    # --- Cutoff sensitivity table ---
    candidate_thresholds = [0.05, 0.1, 0.25, 0.5, 1.0, 2.0]
    print("Cutoff sensitivity  (baseline firing rate)")
    print(f"  {'Threshold (Hz)':>16}  {'Excluded':>9}  {'Remaining':>10}  {'% Kept':>7}")
    print("  " + "─" * 48)
    for thr in candidate_thresholds:
        n_excl = int((baseline_rates < thr).sum())
        n_kept = n_total - n_excl
        print(f"  {thr:>16.2f}  {n_excl:>9d}  {n_kept:>10d}  "
              f"{100 * n_kept / n_total:>6.1f}%")
    print()

    # --- Colour palette ---
    cond_palette = {
        baseline_condition: '#42A5F5',
        non_baseline[0] if len(non_baseline) > 0 else '': '#EF5350',
        non_baseline[1] if len(non_baseline) > 1 else '': '#66BB6A',
    }

    # Floor value so zero-rate units appear on the log axis
    eps = 1e-3

    fig, axes = plt.subplots(1, n_panels, figsize=figsize)
    if n_panels == 1:
        axes = [axes]

    # -------------------------------------------------------------------
    # Panel 0 — log-scale histograms
    # -------------------------------------------------------------------
    ax_hist = axes[0]

    all_nonzero = fr_df['firing_rate_hz'].values
    all_nonzero = all_nonzero[all_nonzero > 0]
    log_lo = np.floor(np.log10(all_nonzero.min())) if len(all_nonzero) else -3
    log_hi = np.ceil(np.log10(fr_df['firing_rate_hz'].max()))
    bins = np.logspace(log_lo, log_hi, 45)

    for cond in condition_order:
        if cond not in pivot.columns:
            continue
        rates = pivot[cond].dropna().values
        rates_plot = np.where(rates <= 0, eps, rates)
        ax_hist.hist(rates_plot, bins=bins, alpha=0.45,
                     color=cond_palette.get(cond, '#9E9E9E'),
                     label=cond, edgecolor='none')

    ax_hist.set_xscale('log')
    ax_hist.set_xlabel("Firing rate (Hz)", fontsize=10)
    ax_hist.set_ylabel("Unit count",       fontsize=10)
    ax_hist.set_title("Distribution per condition\n(log x-axis)", fontsize=10)
    ax_hist.spines['top'].set_visible(False)
    ax_hist.spines['right'].set_visible(False)

    if min_baseline_rate is not None:
        ax_hist.axvline(min_baseline_rate, color='black', linestyle='--',
                        linewidth=1.5, zorder=5,
                        label=f'cutoff = {min_baseline_rate} Hz')

    ax_hist.legend(fontsize=8, frameon=False)

    # -------------------------------------------------------------------
    # Panels 1+ — log-log scatters
    # -------------------------------------------------------------------
    fold_line_styles = ['--', '-.', ':']
    fold_line_color  = '#546E7A'

    for panel_i, comp_cond in enumerate(non_baseline[:2]):
        ax = axes[1 + panel_i]

        if comp_cond not in pivot.columns:
            ax.text(0.5, 0.5, f'no data\nfor {comp_cond}',
                    ha='center', va='center', transform=ax.transAxes, fontsize=9)
            continue

        bl  = pivot[baseline_condition].values
        cmp = pivot[comp_cond].values
        valid_mask = ~(np.isnan(bl) | np.isnan(cmp))
        bl_v  = np.where(bl[valid_mask]  <= 0, eps, bl[valid_mask])
        cmp_v = np.where(cmp[valid_mask] <= 0, eps, cmp[valid_mask])

        # Units with near-zero baseline — the problematic ones
        cutoff_for_highlight = min_baseline_rate if min_baseline_rate else 0.1
        near_zero = bl_v < cutoff_for_highlight

        dot_color = cond_palette.get(comp_cond, '#EF5350')
        ax.scatter(bl_v[~near_zero], cmp_v[~near_zero],
                   s=20, alpha=0.55, color=dot_color,
                   edgecolors='none', zorder=3, label='above cutoff')
        ax.scatter(bl_v[near_zero],  cmp_v[near_zero],
                   s=20, alpha=0.55, color='#BDBDBD',
                   edgecolors='none', zorder=3, label='near-zero baseline')

        # Set axis limits before drawing guide lines
        ax.set_xscale('log')
        ax.set_yscale('log')
        x_lo = bl_v.min() * 0.5
        x_hi = bl_v.max() * 2.0
        y_lo = cmp_v.min() * 0.5
        y_hi = cmp_v.max() * 2.0
        ax.set_xlim(x_lo, x_hi)
        ax.set_ylim(y_lo, y_hi)

        x_line = np.array([x_lo, x_hi])

        # Identity line (1× / no change)
        ax.plot(x_line, x_line, color='black', lw=1.2, zorder=2, label='1×')

        # Fold-change guide lines (above and below identity)
        for fi, k in enumerate(fold_thresholds):
            ls = fold_line_styles[fi % len(fold_line_styles)]
            upper = np.clip(x_line * k,  y_lo, y_hi * 10)
            lower = np.clip(x_line / k,  y_lo / 10, y_hi)
            ax.plot(x_line, upper, color=fold_line_color, lw=1,
                    linestyle=ls, zorder=2, label=f'{k}×')
            ax.plot(x_line, lower, color=fold_line_color, lw=1,
                    linestyle=ls, zorder=2)
            # Label on the right edge
            ax.text(x_hi * 0.95, np.clip(x_hi * k, y_lo, y_hi),
                    f'{k}×', fontsize=7, va='center', ha='right',
                    color=fold_line_color)
            ax.text(x_hi * 0.95, np.clip(x_hi / k, y_lo, y_hi),
                    f'1/{k}×', fontsize=7, va='center', ha='right',
                    color=fold_line_color)

        if min_baseline_rate is not None:
            ax.axvline(min_baseline_rate, color='black', linestyle='--',
                       linewidth=1.5, alpha=0.8,
                       label=f'cutoff = {min_baseline_rate} Hz')

        n_near = int(near_zero.sum())
        n_tot  = len(bl_v)
        ax.set_xlabel(f"Baseline firing rate (Hz)", fontsize=10)
        ax.set_ylabel(f"{comp_cond} firing rate (Hz)", fontsize=10)
        ax.set_title(
            f"Baseline  vs.  {comp_cond}\n"
            f"grey = baseline < {cutoff_for_highlight} Hz  "
            f"({n_near}/{n_tot} units)",
            fontsize=9,
        )
        ax.legend(fontsize=7, frameon=False, loc='upper left')
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)

    if title:
        fig.suptitle(title, fontsize=12, fontweight='bold', y=1.02)

    fig.tight_layout()
    plt.show()
    return fig, axes


# ---------------------------------------------------------------------------
# PCA visualisation
# ---------------------------------------------------------------------------

#: Colours used for individual conditions in trajectory / scree plots.
_CONDITION_COLORS = {
    'baseline':    '#78909C',
    'post_injury': '#EF5350',
    'post_drug':   '#42A5F5',
}
#: Marker shapes per condition (baseline = circle, injury = square, drug = triangle)
_CONDITION_MARKERS = {
    'baseline':    'o',
    'post_injury': 's',
    'post_drug':   '^',
}


def plot_population_trajectory(
    pca_result,
    condition_labels=None,
    figsize=(8, 6),
    title=None,
):
    """Plot the population-state trajectory in PC1 × PC2 space.

    Each condition appears as a labelled point; arrows connect them in order
    to show how the population state moves from baseline → injury → drug.

    The axes also display a mini scree bar chart (inset, top-right) so you can
    judge how much variance the 2-D projection captures.

    Parameters
    ----------
    pca_result : dict
        Output of :func:`~spine_np.analysis.compute_population_pca`.
    condition_labels : dict or None
        Mapping ``{condition_name: display_label}`` for renaming conditions
        in the plot.  Defaults to the raw condition names with underscores
        replaced by spaces.
    figsize : tuple
        Figure size.  Default ``(8, 6)``.
    title : str or None
        Optional suptitle.

    Returns
    -------
    fig, ax : matplotlib Figure and Axes.
    """
    import matplotlib.pyplot as plt

    cond_scores = pca_result['condition_scores']
    ev          = pca_result['explained_variance_ratio']
    cond_order  = pca_result['condition_order']

    if condition_labels is None:
        condition_labels = {c: c.replace('_', ' ') for c in cond_order}

    pc1_label = f"PC1  ({100*ev[0]:.1f}% var)"
    pc2_label = f"PC2  ({100*ev[1]:.1f}% var)" if len(ev) > 1 else "PC2"

    fig, ax = plt.subplots(figsize=figsize)

    # ── Arrows between consecutive conditions ─────────────────────────────
    for i in range(len(cond_order) - 1):
        c0, c1 = cond_order[i], cond_order[i + 1]
        if c0 not in cond_scores.index or c1 not in cond_scores.index:
            continue
        x0 = cond_scores.loc[c0, 'PC1']
        y0 = cond_scores.loc[c0, 'PC2'] if 'PC2' in cond_scores.columns else 0.0
        x1 = cond_scores.loc[c1, 'PC1']
        y1 = cond_scores.loc[c1, 'PC2'] if 'PC2' in cond_scores.columns else 0.0
        ax.annotate(
            '',
            xy=(x1, y1), xytext=(x0, y0),
            arrowprops=dict(
                arrowstyle='->', color='#9E9E9E',
                lw=1.8, connectionstyle='arc3,rad=0.0',
            ),
            zorder=2,
        )

    # ── Condition points ──────────────────────────────────────────────────
    for cond in cond_order:
        if cond not in cond_scores.index:
            continue
        x      = cond_scores.loc[cond, 'PC1']
        y      = cond_scores.loc[cond, 'PC2'] if 'PC2' in cond_scores.columns else 0.0
        color  = _CONDITION_COLORS.get(cond, '#9C27B0')
        marker = _CONDITION_MARKERS.get(cond, 'D')
        ax.scatter(x, y, s=180, color=color, marker=marker,
                   zorder=5, linewidths=0.8, edgecolors='white')
        label = condition_labels.get(cond, cond)
        ax.annotate(
            label,
            xy=(x, y),
            xytext=(0, 11), textcoords='offset points',
            ha='center', va='bottom', fontsize=9,
            color=color, fontweight='bold',
        )

    # ── Zero reference lines ──────────────────────────────────────────────
    ax.axhline(0, color='#ECEFF1', lw=0.8, zorder=0)
    ax.axvline(0, color='#ECEFF1', lw=0.8, zorder=0)

    # ── Axis formatting ───────────────────────────────────────────────────
    ax.set_xlabel(pc1_label, fontsize=10)
    ax.set_ylabel(pc2_label, fontsize=10)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    ax.set_title(
        f"Population state trajectory  (n = {pca_result['n_units']} units)",
        fontsize=10, pad=8,
    )

    if title:
        fig.suptitle(title, fontsize=12, fontweight='bold', y=1.02)

    fig.tight_layout()
    plt.show()
    return fig, ax


def plot_unit_pca(
    pca_result,
    response_df=None,
    color_by='injury_response',
    split_by_shank=False,
    alpha=0.55,
    dot_size=28,
    figsize=(7, 6),
    title=None,
):
    """Scatter each unit in PC1 × PC2 space, coloured by response category.

    Overlaying the response classification onto the PCA geometry shows whether
    the data-driven groupings (PC axes) align with the fold-change categories.
    Tight clusters suggest the classification captures real population
    structure; overlap suggests the boundary is less crisp.

    Parameters
    ----------
    pca_result : dict
        Output of :func:`~spine_np.analysis.compute_population_pca`.
    response_df : pd.DataFrame or None
        Output of :func:`~spine_np.analysis.classify_unit_responses`.
        Required when *color_by* is not ``None``.  Joined on ``cluster_id``.
    color_by : {'injury_response', 'drug_response'} or None
        Which response column to colour by.  If ``None``, all units are
        plotted in a single grey.
    split_by_shank : bool
        If True, produce one sub-panel per shank.  Requires *response_df* to
        contain a ``shank`` column.  Default False.
    alpha : float
        Dot transparency.  Default 0.55.
    dot_size : float
        Marker area (``s`` argument to ``scatter``).  Default 28.
    figsize : tuple
        Figure size per panel.  Default ``(7, 6)``.
    title : str or None
        Optional suptitle.  If None, an auto-title is generated.

    Returns
    -------
    fig, axes : matplotlib Figure and array of Axes.
    """
    import matplotlib.pyplot as plt
    import matplotlib.lines as mlines

    unit_scores = pca_result['unit_scores'].reset_index()   # cluster_id + PC cols
    ev          = pca_result['explained_variance_ratio']

    pc1_label = f"PC1  ({100*ev[0]:.1f}% var)"
    pc2_label = f"PC2  ({100*ev[1]:.1f}% var)" if len(ev) > 1 else "PC2"

    # ── Merge response labels and shank ───────────────────────────────────
    if response_df is not None and color_by is not None:
        cols = ['cluster_id', color_by]
        if 'shank' in response_df.columns:
            cols.append('shank')
        unit_scores = unit_scores.merge(
            response_df[cols].drop_duplicates('cluster_id'),
            on='cluster_id', how='left',
        )

    # ── Category draw order ───────────────────────────────────────────────
    if color_by == 'injury_response':
        cat_order = _INJURY_ORDER + ['newly_active', 'silent_both']
    elif color_by == 'drug_response':
        cat_order = _DRUG_ORDER + ['not_classifiable']
    else:
        cat_order = []

    # ── Set up panels ─────────────────────────────────────────────────────
    if split_by_shank and 'shank' in unit_scores.columns:
        shanks      = sorted(unit_scores['shank'].dropna().unique())
        panel_keys  = shanks
        panel_titles = [f"Shank {int(k)}" for k in shanks]
        get_data     = lambda k: unit_scores[unit_scores['shank'] == k]
    else:
        panel_keys   = [None]
        panel_titles = ['All shanks']
        get_data     = lambda _: unit_scores

    n_panels = len(panel_keys)
    fig, axes = plt.subplots(
        1, n_panels,
        figsize=(figsize[0] * n_panels, figsize[1]),
        sharey=True,
    )
    if n_panels == 1:
        axes = [axes]

    for ax, key, ptitle in zip(axes, panel_keys, panel_titles):
        sub = get_data(key)

        if color_by is None or color_by not in sub.columns:
            ax.scatter(sub['PC1'], sub['PC2'],
                       s=dot_size, color='#90A4AE', alpha=alpha,
                       linewidths=0, zorder=3)
        else:
            for cat in cat_order:
                mask = sub[color_by] == cat
                if mask.sum() == 0:
                    continue
                color = _RESPONSE_COLORS.get(cat, '#9E9E9E')
                ax.scatter(
                    sub.loc[mask, 'PC1'],
                    sub.loc[mask, 'PC2'],
                    s=dot_size, color=color, alpha=alpha,
                    linewidths=0, zorder=3,
                    label=cat.replace('_', ' '),
                )

        ax.axhline(0, color='#ECEFF1', lw=0.8, zorder=0)
        ax.axvline(0, color='#ECEFF1', lw=0.8, zorder=0)
        ax.set_xlabel(pc1_label, fontsize=9)
        ax.set_ylabel(pc2_label if key == panel_keys[0] else '', fontsize=9)
        ax.set_title(f"{ptitle}  (n = {len(sub)})", fontsize=9)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)

    # ── Shared legend (bottom centre) ─────────────────────────────────────
    if color_by is not None and color_by in unit_scores.columns:
        present = [
            c for c in cat_order
            if (unit_scores[color_by] == c).any()
        ]
        handles = [
            mlines.Line2D([], [],
                          marker='o', color='w',
                          markerfacecolor=_RESPONSE_COLORS.get(c, '#9E9E9E'),
                          markersize=7,
                          label=c.replace('_', ' '))
            for c in present
        ]
        fig.legend(
            handles=handles,
            loc='lower center',
            bbox_to_anchor=(0.5, -0.04),
            ncol=len(handles),
            fontsize=8,
            frameon=False,
        )
        fig.subplots_adjust(bottom=0.15)

    auto_title = (
        f"Unit PCA — {color_by.replace('_', ' ') if color_by else 'no colour'}"
        f"  |  n = {pca_result['n_units']} units"
        f"  |  log = {pca_result['log_transform']}, z-scored = {pca_result['scale']}"
    )
    fig.suptitle(title or auto_title, fontsize=9, fontweight='bold')

    fig.tight_layout(rect=[0, 0.1, 1, 0.97])
    plt.show()
    return fig, axes


def plot_pca_loadings(
    pca_result,
    response_df=None,
    color_by='injury_response',
    depth_col='depth',
    alpha=0.55,
    dot_size=28,
    figsize=(12, 4.5),
    title=None,
):
    """Visualise which units drive PC1 and PC2.

    Three panels:

    * **Loading scatter** — PC1 loading vs PC2 loading for every unit,
      coloured by *color_by*.  Units that pull hard on a PC axis appear
      far from the origin; the direction tells you whether they load
      positively or negatively.
    * **Depth vs PC1 loading** — shows whether PC1 is dominated by units
      from a specific laminar zone.
    * **Depth vs PC2 loading** — same for the secondary axis.

    If PC1 is dominated by a subset of units concentrated at a particular
    depth, that depth band likely contains the cell population most
    disrupted by injury — a direct connection to the cell-type hypothesis.

    Parameters
    ----------
    pca_result : dict
        Output of :func:`~spine_np.analysis.compute_population_pca`.
        Must contain ``unit_loadings`` (and optionally ``cluster_ids``).
    response_df : pd.DataFrame or None
        Output of :func:`~spine_np.analysis.classify_unit_responses`.
        Joined on ``cluster_id`` to add response labels and depth.
    color_by : {'injury_response', 'drug_response'} or None
        Column in *response_df* used to colour dots.  If None, all dots
        are grey.
    depth_col : str
        Column in *response_df* with unit depth in µm.  Default ``'depth'``.
    alpha : float
        Dot transparency.  Default 0.55.
    dot_size : float
        Marker area.  Default 28.
    figsize : tuple
        Figure size.  Default ``(12, 4.5)``.
    title : str or None
        Optional suptitle.

    Returns
    -------
    fig, axes : matplotlib Figure and array of three Axes.
    """
    import matplotlib.pyplot as plt
    import matplotlib.lines as mlines

    loadings = pca_result['unit_loadings'].reset_index()   # cluster_id + PC cols
    ev       = pca_result['explained_variance_ratio']

    has_pc2 = 'PC2' in loadings.columns

    pc1_label = f"PC1 loading  ({100*ev[0]:.1f}% var)"
    pc2_label = (f"PC2 loading  ({100*ev[1]:.1f}% var)"
                 if has_pc2 and len(ev) > 1 else "PC2 loading")

    # ── Merge response labels + depth ─────────────────────────────────────
    if response_df is not None:
        cols = ['cluster_id']
        if color_by and color_by in response_df.columns:
            cols.append(color_by)
        if depth_col in response_df.columns:
            cols.append(depth_col)
        loadings = loadings.merge(
            response_df[cols].drop_duplicates('cluster_id'),
            on='cluster_id', how='left',
        )

    # ── Category order ────────────────────────────────────────────────────
    if color_by == 'injury_response':
        cat_order = _INJURY_ORDER + ['newly_active', 'silent_both']
    elif color_by == 'drug_response':
        cat_order = _DRUG_ORDER + ['not_classifiable']
    else:
        cat_order = []

    fig, axes = plt.subplots(1, 3, figsize=figsize)
    ax_scatter, ax_d1, ax_d2 = axes

    def _scatter(ax, x_col, y_col, xlabel, ylabel):
        """Shared scatter helper coloured by response category."""
        if color_by is None or color_by not in loadings.columns:
            ax.scatter(loadings[x_col], loadings[y_col],
                       s=dot_size, color='#90A4AE', alpha=alpha,
                       linewidths=0, zorder=3)
        else:
            for cat in cat_order:
                mask = loadings[color_by] == cat
                if mask.sum() == 0:
                    continue
                ax.scatter(
                    loadings.loc[mask, x_col],
                    loadings.loc[mask, y_col],
                    s=dot_size,
                    color=_RESPONSE_COLORS.get(cat, '#9E9E9E'),
                    alpha=alpha, linewidths=0, zorder=3,
                )
        ax.axhline(0, color='#ECEFF1', lw=0.8, zorder=0)
        ax.axvline(0, color='#ECEFF1', lw=0.8, zorder=0)
        ax.set_xlabel(xlabel, fontsize=9)
        ax.set_ylabel(ylabel, fontsize=9)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)

    # Panel A — loading scatter
    _scatter(ax_scatter, 'PC1', 'PC2' if has_pc2 else 'PC1',
             pc1_label, pc2_label)
    ax_scatter.set_title('Loading space\n(unit weights on each PC)',
                         fontsize=9, pad=6)

    # Panel B — depth vs PC1 loading
    if depth_col in loadings.columns:
        _scatter(ax_d1, 'PC1', depth_col, pc1_label, 'Depth from tip (µm)')
        ax_d1.set_title('Depth vs PC1 loading\n(laminar contribution)',
                        fontsize=9, pad=6)
    else:
        ax_d1.set_visible(False)

    # Panel C — depth vs PC2 loading
    if has_pc2 and depth_col in loadings.columns:
        _scatter(ax_d2, 'PC2', depth_col, pc2_label, '')
        ax_d2.set_title('Depth vs PC2 loading\n(laminar contribution)',
                        fontsize=9, pad=6)
        ax_d2.tick_params(labelleft=False)
    else:
        ax_d2.set_visible(False)

    # ── Shared legend ─────────────────────────────────────────────────────
    if color_by and color_by in loadings.columns:
        present = [
            c for c in cat_order
            if (loadings[color_by] == c).any()
        ]
        handles = [
            mlines.Line2D([], [],
                          marker='o', color='w',
                          markerfacecolor=_RESPONSE_COLORS.get(c, '#9E9E9E'),
                          markersize=7,
                          label=c.replace('_', ' '))
            for c in present
        ]
        fig.legend(
            handles=handles,
            loc='lower center',
            bbox_to_anchor=(0.5, -0.04),
            ncol=len(handles),
            fontsize=8,
            frameon=False,
        )
        fig.subplots_adjust(bottom=0.18)

    auto_title = (
        f"PC Loadings — unit contributions to PC1 & PC2"
        f"  |  n = {pca_result['n_units']} units"
    )
    fig.suptitle(title or auto_title, fontsize=9, fontweight='bold')

    fig.tight_layout(rect=[0, 0.12, 1, 0.97])
    plt.show()
    return fig, axes


# ---------------------------------------------------------------------------
# Population trajectory plot (Churchland-style)
# ---------------------------------------------------------------------------

_TRAJ_DEFAULT_COLORS = {
    'baseline':    '#4878CF',
    'post_injury': '#D65F5F',
    'post_drug':   '#59A14F',
    'post_drug_1': '#76B7B2',
    'post_drug_2': '#59A14F',
}


def _segments(x, y, t, gap_thresh):
    """Split x/y arrays into contiguous segments wherever t jumps by gap_thresh."""
    segs = []
    start = 0
    for i in range(1, len(t)):
        if t[i] - t[i - 1] > gap_thresh:
            segs.append((x[start:i], y[start:i]))
            start = i
    segs.append((x[start:], y[start:]))
    return segs


def plot_population_trajectory(
    traj_result,
    pc_x=1,
    pc_y=2,
    condition_colors=None,
    marker_interval=60.0,
    title=None,
):
    """Plot population state trajectories in PC space.

    Each condition is drawn as a coloured line through PC space.  Temporal
    gaps within combined conditions (e.g. two merged gates) are shown as
    breaks in the line.  A circle marks the start and a square marks the
    end of each condition's trajectory.  Small dots are placed at regular
    time intervals so the speed of state-space travel is visible.

    Parameters
    ----------
    traj_result : dict
        Output of :func:`~spine_np.analysis.compute_trajectory_pca`.
    pc_x : int
        PC number for the horizontal axis. Default 1.
    pc_y : int
        PC number for the vertical axis. Default 2.
    condition_colors : dict, optional
        ``{condition_name: colour}``.  Missing conditions fall back to the
        matplotlib colour cycle.
    marker_interval : float
        Place a time-tick dot every this many seconds within each condition.
        Set to ``None`` to disable. Default ``60.0``.
    title : str, optional
        Figure title. Auto-generated if None.

    Returns
    -------
    fig, ax : matplotlib Figure and Axes
    """
    bin_scores = traj_result['bin_scores']
    bin_info   = traj_result['bin_info']
    ev_ratio   = traj_result['explained_variance_ratio']
    cond_order = traj_result['condition_order']
    bin_size   = traj_result['bin_size']

    pcx_col = f'PC{pc_x}'
    pcy_col = f'PC{pc_y}'

    # ── Colour assignment ─────────────────────────────────────────────────
    prop_cycle = plt.rcParams['axes.prop_cycle'].by_key()['color']
    colors = dict(_TRAJ_DEFAULT_COLORS)
    if condition_colors:
        colors.update(condition_colors)
    for i, cond in enumerate(cond_order):
        if cond not in colors:
            colors[cond] = prop_cycle[i % len(prop_cycle)]

    fig, ax = plt.subplots(figsize=(7, 6))
    gap_thresh = bin_size * 1.5

    for cond in cond_order:
        mask   = (bin_info['condition'] == cond).values
        scores = bin_scores[mask]
        info   = bin_info[mask]
        color  = colors[cond]

        x = scores[pcx_col].values
        y = scores[pcy_col].values
        t = info['bin_center_sec'].values
        t_within = info['time_within_condition_sec'].values

        segs = _segments(x, y, t, gap_thresh)

        # Draw line with NaN breaks between segments
        x_line, y_line = [], []
        for i, (sx, sy) in enumerate(segs):
            if i > 0:
                x_line.append(np.nan)
                y_line.append(np.nan)
            x_line.extend(sx)
            y_line.extend(sy)
        ax.plot(x_line, y_line, color=color, lw=1.8, zorder=2)

        # Start / end markers
        ax.scatter(x[0],  y[0],  color=color, s=70, marker='o',
                   zorder=5, edgecolors='white', linewidths=0.8)
        ax.scatter(x[-1], y[-1], color=color, s=70, marker='s',
                   zorder=5, edgecolors='white', linewidths=0.8)

        # Direction arrow at midpoint of the first contiguous segment
        sx0, sy0 = segs[0]
        if len(sx0) >= 2:
            mid = len(sx0) // 2
            ax.annotate(
                '',
                xy=(sx0[mid], sy0[mid]),
                xytext=(sx0[mid - 1], sy0[mid - 1]),
                arrowprops=dict(
                    arrowstyle='->', color=color, lw=1.5, mutation_scale=14
                ),
                zorder=6,
            )

        # Time-tick markers
        if marker_interval and marker_interval > 0:
            tick_times = np.arange(marker_interval, t_within[-1], marker_interval)
            for tt in tick_times:
                idx = np.argmin(np.abs(t_within - tt))
                ax.scatter(x[idx], y[idx], color=color, s=22,
                           marker='o', zorder=4, alpha=0.75,
                           edgecolors='none')

    # ── Axes ──────────────────────────────────────────────────────────────
    pct = ev_ratio * 100
    ax.set_xlabel(f'{pcx_col}  ({pct[pc_x - 1]:.1f}% var)', fontsize=11)
    ax.set_ylabel(f'{pcy_col}  ({pct[pc_y - 1]:.1f}% var)', fontsize=11)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    # ── Legend ────────────────────────────────────────────────────────────
    legend_handles = [
        Line2D([0], [0], color=colors[c], lw=2, label=c)
        for c in cond_order
    ]
    legend_handles += [
        Line2D([0], [0], marker='o', color='gray', lw=0,
               markersize=7, label='start'),
        Line2D([0], [0], marker='s', color='gray', lw=0,
               markersize=7, label='end'),
    ]
    if marker_interval:
        legend_handles.append(
            Line2D([0], [0], marker='o', color='gray', lw=0,
                   markersize=5, alpha=0.75,
                   label=f'every {int(marker_interval)} s')
        )
    ax.legend(handles=legend_handles, framealpha=0.9, fontsize=9)

    # ── Title ─────────────────────────────────────────────────────────────
    auto_title = (
        f"Population trajectory  |  {traj_result['n_units']} units  "
        f"|  {traj_result['bin_size']} s bins"
    )
    ax.set_title(title or auto_title, fontsize=10)

    fig.tight_layout()
    plt.show()
    return fig, ax


