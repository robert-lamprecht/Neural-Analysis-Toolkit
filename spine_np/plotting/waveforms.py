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


def plot_waveform_stability(
    examples,
    title=None,
    colors=None,
    scale_uv=None,
    figsize=None,
):
    """Baseline vs post-injury waveforms for example units, one column each.

    Each unit's channels are laid out by their probe position (like Phy's
    waveform view). Lines are mean waveforms, shading is ± 1 SD.

    Parameters
    ----------
    examples : list of dict
        One dict per unit with keys ``cluster_id``, ``category``,
        ``baseline_rate_hz``, ``post_rate_hz``, ``depth``, ``positions``
        (n_channels × 2 µm), ``waveforms`` (output of
        :func:`~spine_np.analysis.extract_condition_waveforms` with
        ``'baseline'`` and ``'post'`` keys) and ``similarity``; ``zone`` and
        ``amp_ratio`` (post / baseline peak-to-peak) are optional. Channels
        are drawn at their probe positions (columns by x, true y spacing).
    title : str, optional
        Figure title.
    colors : dict, optional
        ``{'baseline': ..., 'post': ...}``. Default grey and red.
    scale_uv : float, optional
        Vertical scale bar (µV). Default: a round number near 1/3 of the
        largest waveform.
    figsize : tuple, optional
        Default ``(3.2 * n_units, 5.2)``.

    Returns
    -------
    fig, axes
    """
    if colors is None:
        colors = {'baseline': '#616161', 'post': '#D7301F'}
    n = len(examples)
    if figsize is None:
        figsize = (3.2 * n, 5.2)
    fig, axes = plt.subplots(1, n, figsize=figsize, squeeze=False)
    axes = axes[0]

    for ax, ex in zip(axes, examples):
        wf, t = ex['waveforms'], ex['waveforms']['t_ms']
        pos = np.asarray(ex['positions'], dtype=float)
        means = {c: wf[c].mean(axis=0) for c in ('baseline', 'post')}
        sds = {c: wf[c].std(axis=0) for c in ('baseline', 'post')}
        ptp = max(np.ptp(means[c], axis=1).max() for c in means)

        # True probe layout: one column per x position, vertical offset in
        # proportion to the real y spacing (gaps where channels are skipped)
        xs = np.unique(pos[:, 0])
        ys = np.unique(pos[:, 1])
        pitch = np.diff(ys).min() if len(ys) > 1 else 1.0
        col_w = (t[-1] - t[0]) * 1.15
        row_h = ptp * 0.75
        for ci in range(len(pos)):
            x0 = np.searchsorted(xs, pos[ci, 0]) * col_w
            y0 = (pos[ci, 1] - ys.min()) / pitch * row_h
            for cond in ('baseline', 'post'):
                m, s = means[cond][ci], sds[cond][ci]
                ax.fill_between(t + x0, y0 + m - s, y0 + m + s,
                                color=colors[cond], alpha=0.18, lw=0)
                ax.plot(t + x0, y0 + m, color=colors[cond], lw=1.3)

        # Scale bars: 1 ms and scale_uv µV, bottom-left
        sb = scale_uv or float(max(10, round(ptp / 3, -1)))
        x_sb, y_sb = t[0], -ptp * 0.9
        ax.plot([x_sb, x_sb + 1], [y_sb, y_sb], color='black', lw=1.5)
        ax.plot([x_sb, x_sb], [y_sb, y_sb + sb], color='black', lw=1.5)
        ax.text(x_sb + 0.5, y_sb - ptp * 0.08, '1 ms', ha='center', va='top', fontsize=8)
        ax.text(x_sb - 0.15, y_sb + sb / 2, f'{sb:g} µV', ha='right', va='center',
                fontsize=8, rotation=90)

        zone = f" ({ex['zone']})" if ex.get('zone') else ''
        ax.set_title(f"Unit {ex['cluster_id']} · {ex['category']}\n"
                     f"{ex['baseline_rate_hz']:.2g} → {ex['post_rate_hz']:.2g} Hz  ·  "
                     f"{ex['depth']:.0f} µm{zone}\n"
                     f"waveform r = {ex['similarity']:.2f}"
                     + (f"  ·  amplitude × {ex['amp_ratio']:.2f}" if 'amp_ratio' in ex else ''),
                     fontsize=9)
        ax.axis('off')

    handles = [plt.Line2D([], [], color=colors['baseline'], lw=2, label='Baseline'),
               plt.Line2D([], [], color=colors['post'], lw=2, label='Post-injury')]
    fig.legend(handles=handles, loc='lower center', ncol=2, frameon=False,
               fontsize=10, bbox_to_anchor=(0.5, -0.02))
    if title:
        fig.suptitle(title, fontsize=12)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    plt.show()
    return fig, axes


def plot_waveform_stability_summary(
    stability_df,
    r_col='r_peak',
    show_references=False,
    title=None,
    color='#D7301F',
    figsize=(13, 4.6),
):
    """Waveform similarity across injury for every unit.

    A: histogram of r between each unit's mean baseline and mean post-injury
       waveform (number of units per bin), with the median marked.
    B: r against the amplitude ratio (post / baseline, log2 scale) for each
       unit; tracked, healthy units sit near r = 1 and ratio = 1.

    Parameters
    ----------
    stability_df : pd.DataFrame
        Output of :func:`~spine_np.analysis.compute_waveform_stability`.
    r_col : str
        ``'r_peak'`` (default; largest-amplitude channel only) or ``'r'``
        (whole channel block). Used in both panels.
    show_references : bool
        Overlay ``r_split`` (two halves of baseline) and ``r_neighbour``
        (nearest other unit) in panel A, as outlines. Default False.
    title : str, optional
        Figure title.
    color : str
        Colour for the units. Default red.
    figsize : tuple
        Default (13, 4.6).

    Returns
    -------
    fig, (ax_hist, ax_scatter)
    """
    df = stability_df.dropna(subset=[r_col])
    r = df[r_col].values
    fig, (ax, ax_s) = plt.subplots(1, 2, figsize=figsize, gridspec_kw={'width_ratios': [1.2, 1]})

    bins = np.linspace(-1, 1, 41)
    ax.hist(r, bins=bins, color=color, edgecolor='white', linewidth=0.5)
    med = np.median(r)
    ax.axvline(med, color='black', ls='--', lw=1.2)
    ax.text(med, 0.97, f" median r = {med:.2f}", transform=ax.get_xaxis_transform(),
            ha='right' if med > 0.5 else 'left', va='top', fontsize=10)
    if show_references:
        for key, c, lab in (('r_split', '#3F3F46', 'two halves of baseline'),
                            ('r_neighbour', '#9E9E9E', 'nearest other unit')):
            v = stability_df[key].dropna().values
            if len(v):
                ax.hist(v, bins=bins, histtype='step', color=c, lw=1.5, label=lab)
        ax.legend(fontsize=8, loc='upper left', frameon=False)
    ax.set_xlim(-1, 1)
    ax.set_xlabel('Waveform correlation, baseline vs post-injury (r)', fontsize=11)
    ax.set_ylabel('Number of units', fontsize=11)
    ax.spines[['top', 'right']].set_visible(False)
    ax.set_title(f'A  Waveform similarity, all units (n = {len(df)})', loc='left',
                 fontsize=11, fontweight='bold')

    ratio = np.log2(df['amp_ratio'].clip(lower=1 / 64))
    ax_s.scatter(df[r_col], ratio, s=12, color=color, alpha=0.6, edgecolor='none')
    ax_s.axhline(0, color='black', lw=0.8, ls='--')
    ax_s.set_xlim(-1, 1.02)
    ticks = np.arange(-4, 3)
    ax_s.set_yticks(ticks)
    ax_s.set_yticklabels([f"{2.0 ** k:g}×" if k >= 0 else f"1/{2 ** -k:g}×" for k in ticks])
    ax_s.set_ylim(-4.5, 2.5)
    ax_s.set_xlabel('Waveform correlation (r)', fontsize=11)
    ax_s.set_ylabel('Amplitude after / before (log scale)', fontsize=11)
    ax_s.spines[['top', 'right']].set_visible(False)
    ax_s.set_title('B  Shape vs amplitude change', loc='left', fontsize=11, fontweight='bold')

    where = 'largest-amplitude channel' if r_col == 'r_peak' else 'channel block around the largest channel'
    a = stability_df.attrs
    note = (f"r on each unit's {where}  |  units with ≥ {a.get('min_spikes', '?')} spikes in baseline "
            f"and post-injury  |  {a.get('n_spikes', '?')} spikes per condition")
    fig.suptitle(f"{title}\n{note}" if title else note, fontsize=11)
    fig.tight_layout()
    plt.show()
    return fig, (ax, ax_s)


# ---------------------------------------------------------------------------
# ISI analysis plots
# ---------------------------------------------------------------------------

