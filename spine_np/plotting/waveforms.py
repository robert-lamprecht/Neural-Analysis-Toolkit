import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def plot_example_waveforms(
    data_dir,
    units_df=None,
    unit_type='good',
    n_units=3,
    seed=None,
    srate=30000.0,
    figsize=None,
    color='#2C3E50',
):
    """Plot average waveforms for a random sample of units.

    Uses Kilosort template waveforms (templates.npy) on each unit's best
    channel as a qualitative sanity-check that the recording contains real
    spikes.  Panels are bare traces with no axes, annotated with shank and
    depth location (tip / middle / top).

    Parameters
    ----------
    data_dir : str or Path
        Kilosort output directory.  Must contain ``templates.npy``,
        ``spike_clusters.npy``, ``spike_templates.npy``, and
        ``cluster_info.tsv``.
    units_df : pd.DataFrame, optional
        DataFrame from :func:`~spine_np.data_loading.load_units_by_shank_and_depth`.
        If None, loaded from *data_dir* using *unit_type*.
    unit_type : str
        Unit filter when *units_df* is not provided. One of ``'good'``,
        ``'mua'``, ``'good_and_mua'``, ``'all'``. Default ``'good'``.
    n_units : int
        Number of units to randomly sample. Default 3.
    seed : int, optional
        Random seed for reproducibility.
    srate : float
        Sampling rate in Hz for converting template samples to ms. Default 30000.0.
    figsize : tuple, optional
        Figure size. Defaults to ``(3.5 * n_units, 3.0)``.
    color : str
        Waveform line colour. Default ``'#2C3E50'``.

    Returns
    -------
    fig, axes : matplotlib Figure and list of Axes
    """
    from pathlib import Path
    from ..data_loading import load_units_by_shank_and_depth

    data_dir = Path(data_dir)
    rng = np.random.default_rng(seed)

    if units_df is None:
        units_df = load_units_by_shank_and_depth(data_dir, unit_type)

    if units_df.empty:
        print("No units found.")
        return None, None

    n_units = min(n_units, len(units_df))
    sampled = units_df.sample(n=n_units, random_state=int(rng.integers(2**31)))

    templates  = np.load(data_dir / 'templates.npy')            # (n_tmpl, n_t, n_ch)
    spike_clu  = np.load(data_dir / 'spike_clusters.npy').flatten()
    spike_tmpl = np.load(data_dir / 'spike_templates.npy').flatten()

    # Primary template per cluster (most common assignment)
    cluster_to_tmpl = {}
    for cid in sampled['cluster_id'].values:
        mask = spike_clu == cid
        if mask.any():
            cluster_to_tmpl[int(cid)] = int(np.bincount(spike_tmpl[mask]).argmax())

    # Depth section labels per shank: tip (probe tip) / middle / top (dorsal)
    depth_section_map = {}
    for shank, grp in units_df.groupby('sh'):
        depths = grp['depth'].values
        q33, q67 = np.quantile(depths, [1 / 3, 2 / 3])
        for cid, d in zip(grp['cluster_id'].values, depths):
            if d <= q33:
                depth_section_map[int(cid)] = 'tip'
            elif d <= q67:
                depth_section_map[int(cid)] = 'middle'
            else:
                depth_section_map[int(cid)] = 'top'

    n_t  = templates.shape[1]
    n_ch = templates.shape[2]
    t_ms = np.arange(n_t) / srate * 1000.0

    if figsize is None:
        figsize = (3.5 * n_units, 3.0)

    fig, axes = plt.subplots(1, n_units, figsize=figsize)
    if n_units == 1:
        axes = [axes]

    for ax, (_, unit) in zip(axes, sampled.iterrows()):
        cid   = int(unit['cluster_id'])
        shank = int(unit['sh'])

        tmpl_id = cluster_to_tmpl.get(cid)
        if tmpl_id is None:
            ax.set_visible(False)
            continue

        if 'ch' in unit.index and pd.notna(unit['ch']):
            best_ch = min(int(unit['ch']), n_ch - 1)
        else:
            tmpl_all = templates[tmpl_id]
            best_ch  = int(np.argmax(tmpl_all.max(axis=0) - tmpl_all.min(axis=0)))

        waveform = templates[tmpl_id, :, best_ch]
        ax.plot(t_ms, waveform, color=color, linewidth=1.5)

        # L-shaped scale bar (time + amplitude) on the rightmost panel only
        if ax is axes[-1]:
            y_lo, y_hi = ax.get_ylim()
            y_span     = y_hi - y_lo
            x_corner   = t_ms[-1]
            y_corner   = y_lo + y_span * 0.12

            # Horizontal arm — 1 ms time
            ax.plot([x_corner - 1.0, x_corner], [y_corner, y_corner],
                    color=color, linewidth=1.5, solid_capstyle='butt', clip_on=False)
            ax.text(x_corner - 0.5, y_corner - y_span * 0.04, '1 ms',
                    ha='center', va='top', fontsize=7, color=color, clip_on=False)

            # Vertical arm — pick a clean amplitude step (~1/4 of peak-to-trough)
            amp_range = float(np.ptp(waveform))
            mag       = 10.0 ** np.floor(np.log10(max(amp_range / 4, 1e-9)))
            nice_amp  = next(s * mag for s in (1, 2, 5, 10)
                             if s * mag >= amp_range / 4)
            ax.plot([x_corner, x_corner], [y_corner, y_corner + nice_amp],
                    color=color, linewidth=1.5, solid_capstyle='butt', clip_on=False)
            ax.text(x_corner + (t_ms[-1] - t_ms[0]) * 0.03,
                    y_corner + nice_amp / 2,
                    f'{nice_amp:.3g} a.u.',
                    ha='left', va='center', fontsize=7, color=color,
                    rotation=90, clip_on=False)

        depth_label = depth_section_map.get(cid, '')
        ax.set_title(f"Unit {cid}  ·  Shank {shank}  ·  {depth_label}",
                     fontsize=9, pad=8, color='#333333')

        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(False)

    fig.tight_layout()
    plt.show()
    return fig, axes


# ---------------------------------------------------------------------------
# ISI analysis plots
# ---------------------------------------------------------------------------

