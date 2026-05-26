import numpy as np
import pandas as pd


def _infer_srate(split, condition_map, fallback=30000.0):
    """Estimate sampling rate (Hz) from spike times and condition windows.

    For each condition the total wall-clock span (first window start →
    last window end) is known from *condition_map*.  The re-zeroed spike
    times in *split* are in samples measured from that same origin, so
    ``srate ≈ max_spike_sample / span_seconds``.  The median across all
    units and conditions gives a robust estimate.

    Parameters
    ----------
    split : dict
        Output of ``filter_spikes_by_condition``.
    condition_map : dict
        Output of ``build_condition_map``.
    fallback : float
        Value to return if estimation fails. Default 30 000.

    Returns
    -------
    float
        Estimated sampling rate in Hz.
    """
    estimates = []
    for condition, shanks_data in split.items():
        windows = condition_map.get(condition, [])
        if not windows:
            continue
        # Span from first window start to last window end (seconds).
        # This matches the sample-time origin used when building split.
        span_s = windows[-1][1] - windows[0][0]
        if span_s <= 0:
            continue
        for shank_id, units in shanks_data.items():
            for cluster_id, unit_data in units.items():
                spikes = unit_data['spike_times']
                if len(spikes) >= 20:
                    estimates.append(float(np.max(spikes)) / span_s)
    return float(np.median(estimates)) if estimates else fallback


def compute_isi_stats(
    split,
    condition_map,
    srate=None,
    burst_threshold_ms=10.0,
    min_spikes=10,
    max_isi_ms=1000.0,
):
    """Compute per-unit ISI statistics for each condition.

    Metrics returned per unit per condition:

    * **cv2** — local coefficient of variation:
      ``mean(2 |ISI_{n+1} − ISI_n| / (ISI_{n+1} + ISI_n))``.
      Near 0 → clock-like regularity; near 1 → Poisson-like;
      above 1 → bursty.
    * **burst_index** — fraction of ISIs shorter than
      *burst_threshold_ms*.
    * **median_isi_ms** — median ISI in milliseconds.

    ISIs that cross condition-window boundaries (common in combined
    conditions such as post_drug which spans two gates) are removed by
    the *max_isi_ms* ceiling before any metric is computed.

    Parameters
    ----------
    split : dict
        ``{condition: {shank: {cluster_id: {'spike_times': ndarray, ...}}}}``.
        Spike times are in **samples**, re-zeroed to the condition start.
    condition_map : dict
        ``{condition: [(start_sec, end_sec), ...]}``.
    srate : float or None
        Sampling rate in Hz.  If ``None`` (default), it is inferred
        automatically from the spike times and condition windows.
    burst_threshold_ms : float
        ISI threshold (ms) used to define a burst. Default 10 ms.
    min_spikes : int
        Minimum number of spikes a unit must have to be included.
        Default 10.
    max_isi_ms : float
        ISIs longer than this value (ms) are discarded before metric
        computation.  Set to ~1000 ms to remove cross-boundary artefacts
        while retaining genuine long silent periods. Default 1000 ms.

    Returns
    -------
    pd.DataFrame
        Columns: ``cluster_id``, ``shank``, ``depth``, ``condition``,
        ``cv2``, ``burst_index``, ``median_isi_ms``, ``n_spikes``,
        ``n_isis``.
    """
    if srate is None:
        srate = _infer_srate(split, condition_map)

    records = []

    for condition, shanks_data in split.items():
        for shank_id, units in shanks_data.items():
            for cluster_id, unit_data in units.items():
                spike_times = np.sort(unit_data['spike_times'])
                n_spikes = len(spike_times)
                if n_spikes < min_spikes:
                    continue

                # Convert sample-domain ISIs to milliseconds and filter
                isis_ms = np.diff(spike_times) / srate * 1000.0
                isis_ms = isis_ms[isis_ms <= max_isi_ms]
                n_isis = len(isis_ms)

                if n_isis < 2:
                    cv2 = np.nan
                    burst_idx = float(np.mean(isis_ms < burst_threshold_ms)) if n_isis > 0 else np.nan
                    med_isi = float(np.median(isis_ms)) if n_isis > 0 else np.nan
                else:
                    # CV2: pairwise local variability
                    diffs = np.abs(isis_ms[1:] - isis_ms[:-1])
                    sums  = isis_ms[1:] + isis_ms[:-1]
                    cv2 = float(np.mean(2.0 * diffs / sums))
                    burst_idx = float(np.mean(isis_ms < burst_threshold_ms))
                    med_isi   = float(np.median(isis_ms))

                records.append({
                    'cluster_id':    int(cluster_id),
                    'shank':         int(shank_id),
                    'depth':         float(unit_data.get('depth', np.nan)),
                    'condition':     condition,
                    'cv2':           cv2,
                    'burst_index':   burst_idx,
                    'median_isi_ms': med_isi,
                    'n_spikes':      n_spikes,
                    'n_isis':        n_isis,
                })

    return pd.DataFrame(records)


def compute_population_acg(
    split,
    condition_map,
    srate=None,
    max_lag_ms=250.0,
    bin_ms=1.0,
    min_spikes=50,
):
    """Compute Poisson-normalised population autocorrelogram (ACG) per condition.

    Each unit's spike train is binned at *bin_ms* resolution and its ACG is
    computed via FFT (O(n log n)).  The raw ACG is then Poisson-normalised so
    that a homogeneous Poisson process gives ≈1 at every lag:

    .. code-block:: text

        normalised_ACG[lag] = raw_ACG[lag] / (n_spikes² × bin_s / T_active_s)

    Per-unit normalised ACGs are averaged across all units in each condition
    to yield the population mean ± SEM.

    Parameters
    ----------
    split : dict
        ``{condition: {shank: {cluster_id: {'spike_times': ndarray, ...}}}}``.
        Spike times in **samples**, re-zeroed to the condition start.
    condition_map : dict
        ``{condition: [(start_sec, end_sec), ...]}``.  Used to derive the
        active recording duration for Poisson normalisation.
    srate : float or None
        Sampling rate in Hz.  If ``None`` (default), it is inferred
        automatically from the spike times and condition windows.
    max_lag_ms : float
        Maximum lag to return. Default 250 ms.
    bin_ms : float
        Bin size for spike-train discretisation. Default 1 ms.
    min_spikes : int
        Minimum spikes required to include a unit. Default 50.

    Returns
    -------
    dict
        ``{condition: {'bin_centers_ms': ndarray, 'mean_acg': ndarray,
        'sem_acg': ndarray, 'n_units': int}}``.
        ``bin_centers_ms`` starts at *bin_ms* (lag-0 self-coincidences are
        excluded).
    """
    if srate is None:
        srate = _infer_srate(split, condition_map)

    bin_s = bin_ms / 1000.0
    max_lag_bins = int(round(max_lag_ms / bin_ms))
    bin_centers = np.arange(1, max_lag_bins + 1) * bin_ms

    result = {}

    for condition, shanks_data in split.items():
        windows = condition_map.get(condition, [])
        T_active_s = sum(e - s for s, e in windows) if windows else 0.0

        unit_acgs = []
        for shank_id, units in shanks_data.items():
            for cluster_id, unit_data in units.items():
                spike_times = np.sort(unit_data['spike_times'])
                n_spikes = len(spike_times)
                if n_spikes < min_spikes:
                    continue

                spike_s = spike_times / srate

                # Use the total active span as the array length so the FFT
                # window matches the condition duration.
                T_span_s = T_active_s if T_active_s > 0 else (float(spike_s[-1]) + bin_s)
                n_bins = max(int(np.ceil(T_span_s / bin_s)), max_lag_bins + 2)

                # Build discretised spike train
                spike_bin_idx = np.floor(spike_s / bin_s).astype(int)
                spike_bin_idx = spike_bin_idx[spike_bin_idx < n_bins]
                train = np.zeros(n_bins, dtype=np.float32)
                np.add.at(train, spike_bin_idx, 1)

                # FFT-based autocorrelation: |FFT(train)|² → IFFT
                F = np.fft.rfft(train, n=n_bins)
                acg_full = np.fft.irfft(np.abs(F) ** 2, n=n_bins).real

                # Positive lags only (exclude lag-0 self-coincidences)
                acg = acg_full[1: max_lag_bins + 1]

                # Poisson normalisation
                norm = (n_spikes ** 2 * bin_s / T_active_s) if T_active_s > 0 else 1.0
                unit_acgs.append(acg / norm)

        if unit_acgs:
            mat = np.vstack(unit_acgs)          # (n_units, max_lag_bins)
            mean_acg = np.mean(mat, axis=0)
            sem_acg  = np.std(mat, axis=0, ddof=1) / np.sqrt(len(unit_acgs))
        else:
            mean_acg = np.full(max_lag_bins, np.nan)
            sem_acg  = np.full(max_lag_bins, np.nan)

        result[condition] = {
            'bin_centers_ms': bin_centers,
            'mean_acg':       mean_acg,
            'sem_acg':        sem_acg,
            'n_units':        len(unit_acgs),
        }

    return result
