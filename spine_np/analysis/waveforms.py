import numpy as np
import pandas as pd
from pathlib import Path

from ..Helpers.data_loader import readMeta, Int2Volts, ChanGainsIM


def _refractory_fraction(spike_samples, sRate, refractory_ms):
    """Fraction of inter-spike intervals shorter than ``refractory_ms``."""
    if len(spike_samples) < 2:
        return np.nan
    isi_ms = np.diff(np.sort(spike_samples)) / sRate * 1e3
    return float((isi_ms < refractory_ms).mean())


def select_example_units(
    mod_df,
    shanks_data,
    sRate,
    n_per_category=None,
    min_spikes=100,
    refractory_ms=1.5,
    max_refractory_frac=0.01,
    rank_col='amplitude',
):
    """Pick example units by a fixed rule rather than by eye.

    Candidates must have at least ``min_spikes`` spikes in both the baseline
    and post windows used for :func:`compute_unit_modulation`, and fewer than
    ``max_refractory_frac`` of inter-spike intervals inside
    ``refractory_ms``. The top units by ``rank_col`` are taken from each
    category.

    Parameters
    ----------
    mod_df : pd.DataFrame
        Output of :func:`~spine_np.analysis.compute_unit_modulation` (its
        ``attrs`` supply the windows), plus a ``rank_col`` column.
    shanks_data : dict
        Output of :func:`~spine_np.data_loading.load_spikes`.
    sRate : float
        Sampling rate (Hz).
    n_per_category : dict, optional
        ``{category: n}``. Default ``{'facilitated': 2, 'unchanged': 1}``.
    min_spikes : int
        Minimum spikes in each of baseline and post. Default 100.
    refractory_ms : float
        Refractory period (ms). Default 1.5.
    max_refractory_frac : float
        Maximum fraction of ISIs shorter than ``refractory_ms``. Default 0.01.
    rank_col : str
        Column to rank candidates by, highest first. Default ``'amplitude'``.

    Returns
    -------
    pd.DataFrame
        Selected rows of ``mod_df`` with ``n_baseline_spikes``,
        ``n_post_spikes`` and ``refractory_frac`` added, in category order.
    """
    if n_per_category is None:
        n_per_category = {'facilitated': 2, 'unchanged': 1}
    base_dur = sum(e - s for s, e in mod_df.attrs['baseline_windows'])
    post_dur = sum(e - s for s, e in mod_df.attrs['post_windows'])

    spikes = {cid: ud['spike_times'] for units in shanks_data.values()
              for cid, ud in units.items()}
    df = mod_df[mod_df['category'].isin(list(n_per_category))].copy()
    df['n_baseline_spikes'] = np.round(df['baseline_rate_hz'] * base_dur).astype(int)
    df['n_post_spikes'] = np.round(df['post_rate_hz'] * post_dur).astype(int)
    df['refractory_frac'] = [
        _refractory_fraction(spikes[c], sRate, refractory_ms) for c in df['cluster_id']
    ]
    ok = ((df['n_baseline_spikes'] >= min_spikes) & (df['n_post_spikes'] >= min_spikes)
          & (df['refractory_frac'] < max_refractory_frac))

    picks = []
    for cat, n in n_per_category.items():
        cand = df[ok & (df['category'] == cat)].sort_values(rank_col, ascending=False)
        if len(cand) < n:
            print(f"Only {len(cand)} {cat} unit(s) pass the criteria (wanted {n}).")
        picks.append(cand.head(n))
    return pd.concat(picks)


def extract_condition_waveforms(
    bin_path,
    spike_samples,
    windows,
    channels,
    n_spikes=200,
    pre_ms=1.0,
    post_ms=2.0,
    seed=0,
):
    """Extract raw spike waveforms (µV) separately for each condition.

    Parameters
    ----------
    bin_path : str or Path
        SpikeGLX AP binary the sort was run on (e.g. the CatGT
        ``*_tcat.imec0.ap.bin``); its ``.meta`` must sit beside it.
    spike_samples : array-like
        The unit's spike times in samples of that file.
    windows : dict
        ``{condition: [(start_sec, end_sec), ...]}``.
    channels : sequence of int
        Channel indices (rows of the binary) to extract.
    n_spikes : int
        Spikes drawn at random per condition. Default 200.
    pre_ms, post_ms : float
        Window around each spike. Defaults 1.0 and 2.0 ms.
    seed : int
        Random seed for the spike draw. Default 0.

    Returns
    -------
    dict
        ``{condition: array (n_spikes, n_channels, n_samples)}`` in µV, plus
        ``'t_ms'``: sample times relative to the spike.
    """
    bin_path = Path(bin_path)
    meta = readMeta(bin_path)
    sRate = float(meta['imSampRate'])
    n_chan = int(meta['nSavedChans'])
    n_samp = int(meta['fileSizeBytes']) // (2 * n_chan)
    raw = np.memmap(bin_path, dtype='int16', mode='r', shape=(n_samp, n_chan))
    channels = np.asarray(channels)
    uv = Int2Volts(meta) / ChanGainsIM(meta)[0][channels] * 1e6

    pre, post = int(round(pre_ms * sRate / 1e3)), int(round(post_ms * sRate / 1e3))
    offsets = np.arange(-pre, post)
    spike_samples = np.asarray(spike_samples, dtype=np.int64)
    rng = np.random.default_rng(seed)

    out = {'t_ms': offsets / sRate * 1e3}
    for cond, wins in windows.items():
        sel = np.zeros(len(spike_samples), bool)
        for s, e in wins:
            sel |= (spike_samples >= s * sRate) & (spike_samples < e * sRate)
        idx = spike_samples[sel]
        idx = idx[(idx >= pre) & (idx < n_samp - post)]
        if len(idx) > n_spikes:
            idx = np.sort(rng.choice(idx, n_spikes, replace=False))
        wf = np.stack([raw[i - pre:i + post, channels] for i in idx]) if len(idx) else \
            np.empty((0, len(offsets), len(channels)))
        out[cond] = wf.transpose(0, 2, 1).astype(np.float32) * uv[None, :, None]
    return out


def nearest_channels(peak_channel, channel_positions, n=6):
    """The ``n`` channels closest to ``peak_channel`` (peak first)."""
    pos = np.asarray(channel_positions, dtype=float)
    d = np.linalg.norm(pos - pos[peak_channel], axis=1)
    return np.argsort(d, kind='stable')[:n]


def waveform_similarity(mean_a, mean_b):
    """Pearson correlation between two mean waveforms (channels × samples)."""
    a, b = np.ravel(mean_a), np.ravel(mean_b)
    return float(np.corrcoef(a, b)[0, 1])


def _channels_within(peak_channel, channel_positions, radius_um):
    """Channels within ``radius_um`` of the peak channel (same shank on NP2)."""
    pos = np.asarray(channel_positions, dtype=float)
    d = np.linalg.norm(pos - pos[peak_channel], axis=1)
    return np.where(d <= radius_um)[0]


def active_channels(mean_waveform, candidate_channels, n=8):
    """The ``n`` candidate channels with the largest peak-to-peak amplitude.

    Parameters
    ----------
    mean_waveform : array (n_candidates, n_samples)
        Mean waveform on ``candidate_channels``.
    candidate_channels : array-like
        Channel indices matching the rows of ``mean_waveform``.
    n : int
        Number of channels to keep. Default 8.

    Returns
    -------
    channels : np.ndarray
        Selected channel indices, largest amplitude first.
    rows : np.ndarray
        Their row positions in ``mean_waveform``.
    """
    ptp = np.ptp(mean_waveform, axis=1)
    rows = np.argsort(ptp)[::-1][:n]
    return np.asarray(candidate_channels)[rows], rows


def footprint_channels(mean_waveform, candidate_channels, channel_positions, rows=3):
    """A contiguous block of channels around a unit's largest-amplitude channel.

    The centre is the candidate channel with the largest peak-to-peak
    amplitude in ``mean_waveform``; the block is both columns of that shank
    within ``rows`` channel rows above and below it (on NP2.0, 15 µm pitch,
    so rows=3 is about ±45 µm and 14 channels).

    Parameters
    ----------
    mean_waveform : array (n_candidates, n_samples)
        Mean waveform on ``candidate_channels``.
    candidate_channels : array-like
        Channel indices matching the rows of ``mean_waveform``.
    channel_positions : array (n_channels, 2)
        Probe channel positions (µm).
    rows : int
        Rows above and below the centre. Default 3.

    Returns
    -------
    channels : np.ndarray
        Selected channel indices, centre (largest) first.
    sel : np.ndarray
        Their row positions in ``mean_waveform``.
    """
    cand = np.asarray(candidate_channels)
    pos = np.asarray(channel_positions, dtype=float)[cand]
    ptp = np.ptp(mean_waveform, axis=1)
    c = int(np.argmax(ptp))
    ys = np.unique(pos[:, 1])
    pitch = np.diff(ys).min() if len(ys) > 1 else 1.0
    near = ((np.abs(pos[:, 1] - pos[c, 1]) <= rows * pitch + 1e-6)
            & (np.abs(pos[:, 0] - pos[c, 0]) <= 2 * pitch + 40))
    sel = np.where(near)[0]
    sel = np.concatenate([[c], sel[sel != c]])
    return cand[sel], sel


def compute_waveform_stability(
    bin_path,
    shanks_data,
    peak_channels,
    channel_positions,
    windows,
    time_offset_sec=0.0,
    min_spikes=50,
    n_spikes=100,
    rows=3,
    radius_um=100.0,
    references=True,
    seed=0,
    dataset=None,
):
    """Baseline-vs-post waveform similarity for every unit, with references.

    For each unit with at least ``min_spikes`` spikes in both windows, a
    contiguous block of channels around its largest baseline channel (see
    :func:`footprint_channels`) is used, and on those channels:

    - ``r_peak``: Pearson r between the baseline and post mean waveforms on
      the largest-amplitude channel only.
    - ``r``: the same over the whole channel block.
    - ``amp_ratio``: post / baseline peak-to-peak on the largest channel.
    - ``r_split``: r between mean waveforms of two random halves of the
      baseline spikes (how high r gets with no change; noise ceiling).
    - ``r_neighbour``: r between this unit's baseline mean and the baseline
      mean of the nearest other unit on the same channels (how high r gets
      for two different units).

    Parameters
    ----------
    bin_path : str or Path
        The AP binary the sort was run on (e.g. CatGT ``*_tcat.imec0.ap.bin``).
    shanks_data : dict
        Output of :func:`~spine_np.data_loading.load_spikes`.
    peak_channels : dict
        ``{cluster_id: peak channel index}`` (e.g. ``cluster_info.tsv`` ``ch``).
    channel_positions : array (n_channels, 2)
        Probe channel positions (µm).
    windows : dict
        ``{'baseline': [(s, e), ...], 'post': [(s, e), ...]}`` in seconds, in
        the same time base as ``shanks_data`` spike times.
    time_offset_sec : float
        Added to spike and window times to index the binary, when the data
        were shifted so t = 0 is not the file start. Default 0.
    min_spikes : int
        Minimum spikes in each window. Default 50.
    n_spikes : int
        Spikes drawn per window. Default 100.
    rows : int
        Channel rows above and below the largest channel. Default 3.
    radius_um : float
        Search radius around the sorter's peak channel for the largest
        channel. Default 100.
    references : bool
        Also compute ``r_split`` and ``r_neighbour`` (slower: one extra read
        per unit). Default True.
    seed : int
        Random seed. Default 0.
    dataset : str, optional
        Stored in a ``dataset`` column.

    Returns
    -------
    pd.DataFrame
        One row per unit: dataset, cluster_id, depth, n_baseline, n_post,
        r_peak, r, amp_ratio, r_split, r_neighbour (NaN without references).
    """
    from ..Helpers.data_loader import readMeta
    sRate = float(readMeta(Path(bin_path))['imSampRate'])
    shift = int(round(time_offset_sec * sRate))
    win = {k: [(s + time_offset_sec, e + time_offset_sec) for s, e in v] for k, v in windows.items()}
    pos = np.asarray(channel_positions, dtype=float)
    rng = np.random.default_rng(seed)

    units = {cid: (ud['spike_times'] + shift, float(ud['depth']))
             for sh in shanks_data.values() for cid, ud in sh.items()}

    def _count(spk, ws):
        t = spk / sRate
        return int(sum(((t >= s) & (t < e)).sum() for s, e in ws))

    eligible = [c for c, (spk, _) in units.items()
                if _count(spk, win['baseline']) >= min_spikes and _count(spk, win['post']) >= min_spikes]
    pk = {c: int(peak_channels[c]) for c in eligible}

    records = []
    for cid in eligible:
        spk, depth = units[cid]
        cand = _channels_within(pk[cid], pos, radius_um)
        wf = extract_condition_waveforms(bin_path, spk, win, cand, n_spikes=n_spikes,
                                         seed=int(rng.integers(1 << 31)))
        base, post = wf['baseline'], wf['post']
        chans, sel = footprint_channels(base.mean(0), cand, pos, rows)
        mb, mp = base.mean(0)[sel], post.mean(0)[sel]
        r = waveform_similarity(mb, mp)
        r_peak = waveform_similarity(mb[0], mp[0])   # largest channel is first
        amp_ratio = np.ptp(mp[0]) / np.ptp(mb[0]) if np.ptp(mb[0]) > 0 else np.nan
        half = rng.permutation(len(base))
        r_split = (waveform_similarity(base[half[::2]].mean(0)[sel], base[half[1::2]].mean(0)[sel])
                   if references else np.nan)
        # nearest other eligible unit by peak-channel distance
        others = [c for c in eligible if c != cid]
        r_nb = np.nan
        if references and others:
            dist = [np.linalg.norm(pos[pk[c]] - pos[pk[cid]]) for c in others]
            nb = others[int(np.argmin(dist))]
            wnb = extract_condition_waveforms(bin_path, units[nb][0], {'baseline': win['baseline']},
                                              chans, n_spikes=n_spikes, seed=int(rng.integers(1 << 31)))
            r_nb = waveform_similarity(mb, wnb['baseline'].mean(0))
        records.append({'dataset': dataset, 'cluster_id': cid, 'depth': depth,
                     'n_baseline': _count(spk, win['baseline']), 'n_post': _count(spk, win['post']),
                     'r_peak': r_peak, 'r': r, 'amp_ratio': amp_ratio, 'r_split': r_split, 'r_neighbour': r_nb})
    df = pd.DataFrame(records)
    df.attrs.update({'min_spikes': min_spikes, 'n_spikes': n_spikes,
                     'rows': rows, 'radius_um': radius_um})
    print(f"{dataset or 'Waveform stability'}: {len(df)} units with >= {min_spikes} spikes in both windows")
    return df
