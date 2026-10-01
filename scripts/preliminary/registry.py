import io, contextlib
from pathlib import Path
import numpy as np
from spine_np.data_loading import load_spikes
from spine_np.conditions import (parse_gate_boundaries, build_condition_map,
                                 build_condition_map_from_times)

ROOT = Path(r"D:\Rob\Preliminary Datasets")

# Which Phy labels to load: 'good_and_mua' (default) or 'good'. Set via env SPINE_UNIT_TYPE.
import os
UNIT_TYPE = os.environ.get('SPINE_UNIT_TYPE', 'good_and_mua')

# name -> phy folder, recording name, gate -> condition mapping (or timestamps).
# time_zero_gate: gate whose start is t = 0, when the sort also contains
# earlier gates that are not part of the analysis.
DATASETS = {
    '001': dict(
        phy=ROOT / r"Leviticus_20250509\catgt_Leviticus_20250509_g0\Leviticus_20250509_g0_imec0\imec0_sglxsort\phy",
        recording='Leviticus_20250509',
        conditions={0: 'baseline', 1: 'post_injury'},
    ),  # Leviticus
    '002': dict(
        phy=ROOT / r"Stimmy_20251003\catgt_Stimmy_20251003_g1\Stimmy_20251003_g1_imec0\imec0_ks4",
        recording='Stimmy_20251003',
        conditions={1: 'baseline', 3: 'post_injury'},
    ),  # Stimmy
    '003': dict(
        phy=ROOT / r"Peach_20250808\catgt_Peach_20250808_g0\Peach_20250808_g0_imec0\imec0_sglxsort\sorting\sorter_output",  # hand-curated
        recording='Peach_20250808',
        conditions={0: 'baseline', 1: 'post_injury'},
    ),  # Peach
    '004': dict(
        phy=ROOT / r"MCER_009\catgt_MCER_009_g0\MCER_009_g0_imec0\imec0_sglxsort\phy",
        recording='MCER_009',
        # g0/g1 are before a probe adjustment and g5 (drug) is not analysed
        conditions={2: 'baseline', 3: 'baseline', 4: 'post_injury'},
        combine={'baseline': [2, 3]},
        time_zero_gate=2,
    ),  # MCER_009
    '005': dict(
        phy=ROOT / r"Aqua\catgt_Aqua_g0\Aqua_g0_imec0\imec0_sglxsort\phy",
        recording='Aqua',
        transitions=[('baseline', 0), ('post_injury', 16 * 60 + 40), ('post_drug', 31 * 60 + 40)],
    ),  # Aqua
    # Baseline-only recordings (post-injury not usable): anaesthetic comparison only
    '006': dict(
        phy=ROOT / r"Wave_20251002\catgt_Wave_20251002_g0\Wave_20251002_g0_imec0\imec0_sglxsort\sorting\sorter_output",
        recording='Wave_20251002',
        conditions={0: 'baseline'},
        baseline_only=True,
    ),  # Wave
    '007': dict(
        phy=ROOT / r"Tangerine_20250730\catgt_tangerine_20250730_g0\tangerine_20250730_g0_imec0\imec0_sglxsort\sorting\sorter_output",
        recording='tangerine_20250730',
        conditions={0: 'baseline'},
        baseline_only=True,
    ),  # Tangerine
}


def time_offset_sec(name):
    """Seconds from the start of the sorted file to this dataset's t = 0."""
    d = DATASETS[name]
    if 'time_zero_gate' not in d:
        return 0.0
    with contextlib.redirect_stdout(io.StringIO()):
        b = parse_gate_boundaries(ROOT / d['phy'].parts[len(ROOT.parts)], d['recording'])
    return b[d['time_zero_gate']]['start_sec']


def load_dataset(name, quiet=True, unit_type=None):
    """Spikes, units, gate boundaries and condition map, with t = 0 at the
    dataset's time_zero_gate (spike times shifted to match)."""
    d = DATASETS[name]
    folder = ROOT / d['phy'].parts[len(ROOT.parts)]
    ctx = contextlib.redirect_stdout(io.StringIO()) if quiet else contextlib.nullcontext()
    with ctx:
        shanks_data, units = load_spikes(d['phy'], type=unit_type or UNIT_TYPE)
        tz = d.get('time_zero_gate')
        boundaries = parse_gate_boundaries(folder, d['recording'], ref_gate=tz)
        if tz is not None:
            shift = int(round(time_offset_sec(name) * boundaries[tz]['sRate']))
            for sh in shanks_data.values():
                for ud in sh.values():
                    ud['spike_times'] = ud['spike_times'].astype(np.int64) - shift
        if 'transitions' in d:
            cmap = build_condition_map_from_times(d['transitions'], gate_boundaries=boundaries)
        else:
            cmap = build_condition_map(boundaries, conditions=d['conditions'], combine=d.get('combine'))
    return shanks_data, units, boundaries, cmap
