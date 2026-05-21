import numpy as np
import pandas as pd


def compute_firing_rates(split, condition_map):
    """Compute per-unit firing rate for each condition.

    The firing rate denominator is the **sum of active recording durations**
    across all windows in a condition. For combined conditions this excludes
    the zero-padded gap between gates, preventing underestimation of firing
    rate in those conditions.

    Parameters
    ----------
    split : dict
        ``{condition_name: shanks_data}`` — output of
        :func:`~spine_np.conditions.filter_spikes_by_condition`.
    condition_map : dict
        ``{condition_name: [(start_sec, end_sec), ...]}`` — output of
        :func:`~spine_np.conditions.build_condition_map`. Used to derive
        the correct active duration per condition.

    Returns
    -------
    pd.DataFrame
        Columns: ``cluster_id``, ``shank``, ``condition``,
        ``firing_rate_hz``, ``n_spikes``, ``active_duration_sec``.
    """
    records = []

    for condition, shanks_data in split.items():
        # Sum of window durations — gaps are NOT counted
        active_duration = sum(
            end - start for start, end in condition_map[condition]
        )

        for shank_id, units in shanks_data.items():
            for cluster_id, unit_data in units.items():
                n_spikes = unit_data['n_spikes']
                records.append({
                    'cluster_id':          cluster_id,
                    'shank':               shank_id,
                    'depth':               unit_data.get('depth', np.nan),
                    'condition':           condition,
                    'firing_rate_hz':      n_spikes / active_duration,
                    'n_spikes':            n_spikes,
                    'active_duration_sec': active_duration,
                })

    df = pd.DataFrame(records)

    # Summary
    print("Firing rate summary (mean ± std across units):")
    for cond in df['condition'].unique():
        sub = df[df['condition'] == cond]['firing_rate_hz']
        print(f"  {cond:20s}  {sub.mean():.2f} ± {sub.std():.2f} Hz  "
              f"(n={len(sub)} units)")

    return df
