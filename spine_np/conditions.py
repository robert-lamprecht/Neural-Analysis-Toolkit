import re
import numpy as np
from pathlib import Path
from datetime import datetime

from .Helpers.data_loader import readMeta


# Default condition labels for a standard 4-gate experiment
DEFAULT_CONDITIONS = {
    0: 'baseline',
    1: 'post_injury',
    2: 'post_drug_1',
    3: 'post_drug_2',
}


def _catgt_first_gate(parent_dir, recording_name):
    """Return the first gate CatGT concatenated, from its ``catgt_{name}_gN`` folder.

    CatGT names its output folder after the first gate in the ``-g`` range,
    and spike times from a sort of that output are zeroed at that gate's
    start. Returns None if there is not exactly one such folder.
    """
    pattern = re.compile(rf'^catgt_{re.escape(recording_name)}_g(\d+)$')
    gates = [int(m.group(1)) for d in Path(parent_dir).iterdir()
             if d.is_dir() and (m := pattern.match(d.name))]
    return gates[0] if len(gates) == 1 else None


def parse_gate_boundaries(parent_dir, recording_name, ref_gate=None):
    """Parse gate start/end times from SpikeGLX AP meta files.

    Scans the parent directory for gate folders matching
    ``{recording_name}_gN``, reads each gate's meta file, and computes
    start/end times in seconds relative to the start of ``ref_gate``, the
    first gate in the sort, so they line up with spike times.

    Expected folder structure::

        parent_dir/
            {recording_name}_g0/
                {recording_name}_g0_imec0/
                    {recording_name}_g0_t0.imec0.ap.meta
            {recording_name}_g1/
                ...

    Parameters
    ----------
    parent_dir : str or Path
        Folder containing all gate subdirectories.
    recording_name : str
        Base recording name, e.g. ``'Payload'``.
    ref_gate : int, optional
        Gate whose start is t=0. Defaults to the first gate of the
        ``catgt_{recording_name}_gN`` folder in ``parent_dir`` (e.g. 1 for a
        sort of gates 1-3), falling back to the lowest gate found. Gates
        before ``ref_gate`` get negative times.

    Returns
    -------
    dict
        ``{gate_num: {'start_sec', 'end_sec', 'duration_sec',
                      'n_samples', 'sRate'}}``
        All times are in seconds relative to the start of ``ref_gate``.
    """
    parent_dir = Path(parent_dir)
    gate_pattern = re.compile(rf'^{re.escape(recording_name)}_g(\d+)$')

    gate_dirs = {}
    for d in sorted(parent_dir.iterdir()):
        if d.is_dir():
            m = gate_pattern.match(d.name)
            if m:
                gate_dirs[int(m.group(1))] = d

    if not gate_dirs:
        raise FileNotFoundError(
            f"No gate folders found in {parent_dir} matching '{recording_name}_gN'"
        )

    print(f"Found {len(gate_dirs)} gate(s): {sorted(gate_dirs.keys())}")

    # --- Read each gate's meta file ---
    raw = {}
    for gate_num in sorted(gate_dirs.keys()):
        gate_dir   = gate_dirs[gate_num]
        imec_dir   = gate_dir  / f"{recording_name}_g{gate_num}_imec0"
        meta_path  = imec_dir  / f"{recording_name}_g{gate_num}_t0.imec0.ap.meta"

        if not meta_path.exists():
            raise FileNotFoundError(f"Meta file not found: {meta_path}")

        meta   = readMeta(meta_path)
        sRate  = float(meta['imSampRate'])
        n_chan = int(meta['nSavedChans'])
        n_samp = int(meta['fileSizeBytes']) // (2 * n_chan)  # int16 = 2 bytes

        create_time = datetime.fromisoformat(meta['fileCreateTime'])

        raw[gate_num] = {
            'create_time':  create_time,
            'sRate':        sRate,
            'n_samples':    n_samp,
            'duration_sec': n_samp / sRate,
        }

        print(f"  g{gate_num}: {create_time}  |  duration {n_samp / sRate:.1f} s  ({n_samp:,} samples)")

    # --- Compute start/end relative to the first sorted gate ---
    if ref_gate is None:
        ref_gate = _catgt_first_gate(parent_dir, recording_name)
        if ref_gate is None:
            ref_gate = min(raw)
    if ref_gate not in raw:
        raise ValueError(f"ref_gate g{ref_gate} not among gates found: {sorted(raw)}")
    print(f"Times are relative to the start of g{ref_gate}")
    t0 = raw[ref_gate]['create_time']
    boundaries = {}
    for gate_num, info in raw.items():
        start = (info['create_time'] - t0).total_seconds()
        boundaries[gate_num] = {
            'start_sec':    start,
            'end_sec':      start + info['duration_sec'],
            'duration_sec': info['duration_sec'],
            'n_samples':    info['n_samples'],
            'sRate':        info['sRate'],
        }

    print()
    for gate_num, b in boundaries.items():
        print(f"  g{gate_num}: [{b['start_sec']:.1f}s → {b['end_sec']:.1f}s]")

    return boundaries


def build_condition_map(gate_boundaries, conditions=None, combine=None):
    """Map gate boundaries to named experimental conditions.

    Parameters
    ----------
    gate_boundaries : dict
        Output of :func:`parse_gate_boundaries`.
    conditions : dict, optional
        ``{gate_num: condition_name}``.
        Defaults to ``{0:'baseline', 1:'post_injury',
                       2:'post_drug_1', 3:'post_drug_2'}``.
    combine : dict, optional
        ``{new_name: [gate_num, ...]}``.
        Merges multiple gates into one condition. The real-time gap
        between gates is preserved (not collapsed).
        e.g. ``{'post_drug': [2, 3]}``

    Returns
    -------
    dict
        ``{condition_name: [(start_sec, end_sec), ...]}``
        Combined conditions have one tuple per gate.
    """
    if conditions is None:
        conditions = {
            k: DEFAULT_CONDITIONS[k]
            for k in gate_boundaries
            if k in DEFAULT_CONDITIONS
        }

    # Build initial per-gate map, accumulating windows for shared condition names
    condition_map = {}
    for gate_num in sorted(conditions.keys()):
        cond_name = conditions[gate_num]
        if gate_num not in gate_boundaries:
            print(f"Warning: g{gate_num} not found in boundaries — skipping.")
            continue
        b = gate_boundaries[gate_num]
        condition_map.setdefault(cond_name, []).append((b['start_sec'], b['end_sec']))

    # Apply combinations
    if combine:
        for new_name, gate_nums in combine.items():
            windows = []
            names_to_remove = set()
            for gate_num in sorted(gate_nums):
                if gate_num not in gate_boundaries:
                    print(f"Warning: g{gate_num} not found — skipping in combine.")
                    continue
                b = gate_boundaries[gate_num]
                windows.append((b['start_sec'], b['end_sec']))
                # Only remove the old individual entry if it has a different name
                old_name = conditions.get(gate_num)
                if old_name and old_name != new_name:
                    names_to_remove.add(old_name)

            if windows:
                condition_map[new_name] = windows
                for old_name in names_to_remove:
                    condition_map.pop(old_name, None)

    print("\nCondition map:")
    for name, windows in condition_map.items():
        total = sum(e - s for s, e in windows)
        win_str = ', '.join(f"[{s:.0f}s→{e:.0f}s]" for s, e in windows)
        print(f"  {name:20s}  {total:7.1f}s  {win_str}")

    return condition_map


def build_condition_map_from_times(transitions, gate_boundaries=None, end_sec=None):
    """Map within-recording timestamps to named conditions (single-gate experiments).

    Use this instead of :func:`build_condition_map` when the baseline,
    post-injury and post-drug periods are all recorded in **one gate** and are
    separated by event timestamps rather than gate breaks.

    Parameters
    ----------
    transitions : list[tuple[str, float]]
        Ordered ``(condition_name, start_sec)`` pairs, where ``start_sec`` is
        seconds from the recording (gate 0) start. Each condition runs until
        the next one begins; the last runs to ``end_sec``.
        e.g. ``[('baseline', 0), ('post_injury', 3660), ('post_drug', 4800)]``
    gate_boundaries : dict, optional
        Output of :func:`parse_gate_boundaries`. When given (and ``end_sec`` is
        not supplied) the final condition runs to the gate's end.
    end_sec : float, optional
        Explicit end time (s) for the final condition. Overrides the duration
        taken from ``gate_boundaries``.

    Returns
    -------
    dict
        ``{condition_name: [(start_sec, end_sec)]}`` — identical in format to
        :func:`build_condition_map`, so every downstream function works
        unchanged.
    """
    if not transitions:
        raise ValueError("transitions must contain at least one (name, start_sec) pair.")

    # Sort by start time so the windows come out in chronological order
    transitions = sorted(transitions, key=lambda t: t[1])
    starts = [float(s) for _, s in transitions]

    # Resolve the end time of the final condition
    if end_sec is None:
        if gate_boundaries is not None:
            end_sec = gate_boundaries[0]['end_sec']
        else:
            raise ValueError(
                "Provide end_sec or gate_boundaries so the final condition has an end time."
            )
    end_sec = float(end_sec)

    if starts[-1] >= end_sec:
        raise ValueError(
            f"Last transition start ({starts[-1]:.1f}s) is at or past end_sec ({end_sec:.1f}s)."
        )

    condition_map = {}
    for i, (name, start) in enumerate(transitions):
        stop = starts[i + 1] if i + 1 < len(transitions) else end_sec
        condition_map.setdefault(name, []).append((float(start), float(stop)))

    print("\nCondition map:")
    for name, windows in condition_map.items():
        total = sum(e - s for s, e in windows)
        win_str = ', '.join(f"[{s:.0f}s→{e:.0f}s]" for s, e in windows)
        print(f"  {name:20s}  {total:7.1f}s  {win_str}")

    return condition_map


def filter_spikes_by_condition(shanks_data, condition_map, gate_boundaries):
    """Split shanks_data into per-condition dicts with spike times re-zeroed.

    Spike times are re-zeroed to the start of the condition's first window.
    For combined conditions the gap between windows is preserved, so timing
    remains representative of real elapsed time.

    If ``amplitudes`` are present in the unit data they are filtered with
    the same mask so the arrays stay aligned.

    Parameters
    ----------
    shanks_data : dict
        Output of :func:`~spine_np.data_loading.load_spikes` or
        :func:`~spine_np.data_loading.load_spikes_with_amps`.
    condition_map : dict
        Output of :func:`build_condition_map`.
    gate_boundaries : dict
        Output of :func:`parse_gate_boundaries`. The sampling rate is
        read directly from here so it is never hard-coded.

    Returns
    -------
    dict
        ``{condition_name: shanks_data_filtered}`` — same nested structure
        as the input ``shanks_data``.
    """
    # Pull sRate from g0 metadata (all gates share the same rate)
    sRate = gate_boundaries[0]['sRate']
    print(f"Using sRate from metadata: {sRate} Hz")
    result = {}

    for condition, windows in condition_map.items():
        # All times re-zeroed to the start of the first window
        t_zero_sample = int(windows[0][0] * sRate)
        sample_windows = [(int(s * sRate), int(e * sRate)) for s, e in windows]

        condition_shanks = {}

        for shank_id, units in shanks_data.items():
            condition_units = {}

            for cluster_id, unit_data in units.items():
                spike_times = unit_data['spike_times']
                has_amps    = 'amplitudes' in unit_data

                filtered_spikes = []
                filtered_amps   = [] if has_amps else None

                for start_s, end_s in sample_windows:
                    mask = (spike_times >= start_s) & (spike_times < end_s)
                    filtered_spikes.append(spike_times[mask])
                    if has_amps:
                        filtered_amps.append(unit_data['amplitudes'][mask])

                filtered_spikes = np.concatenate(filtered_spikes) - t_zero_sample

                condition_units[cluster_id] = {
                    **{k: v for k, v in unit_data.items()
                       if k not in ('spike_times', 'amplitudes', 'n_spikes')},
                    'spike_times': filtered_spikes,
                    'n_spikes':    len(filtered_spikes),
                }

                if has_amps:
                    condition_units[cluster_id]['amplitudes'] = np.concatenate(filtered_amps)

            condition_shanks[shank_id] = condition_units

        result[condition] = condition_shanks

        total = sum(
            u['n_spikes']
            for units in condition_shanks.values()
            for u in units.values()
        )
        print(f"  {condition:20s}  {total:>10,} spikes")

    return result
