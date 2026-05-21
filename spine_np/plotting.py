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
