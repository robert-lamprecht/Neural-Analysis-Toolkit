"""Regenerate every presentation figure under the 001-005 names."""
import sys, io, contextlib, warnings
import matplotlib
matplotlib.use("Agg")
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
from registry import DATASETS, load_dataset, time_offset_sec, UNIT_TYPE
TAG = ' · good units only' if UNIT_TYPE == 'good' else ''
from spine_np.analysis import (compute_depth_rate_timecourse, compute_unit_modulation,
                               assign_depth_zones, test_zone_modulation, select_example_units,
                               extract_condition_waveforms, nearest_channels,
                               waveform_similarity, compute_trajectory_pca)
from spine_np.plotting import (plot_depth_rate_timecourse, plot_unit_modulation,
                               plot_modulation_summary, plot_waveform_stability,
                               plot_sorter_drift, plot_state_space, plot_binned_raster)

OUT = sys.argv[1]
THIRDS = ('deep', 'intermediate', 'shallow')
HALVES = ('deep', 'intermediate')
ZONE_ORDER = ['shallow', 'intermediate', 'deep']
THREE_ZONE = {'005'}          # single-shank probe spanning the cord


def slug(name):
    return name                                  # '001' -> '001'


def save(fig, stem):
    fig.savefig(f"{OUT}/{stem}.png", dpi=110, bbox_inches="tight")
    matplotlib.pyplot.close(fig)


mods = []
for name, d in DATASETS.items():
    if d.get('baseline_only'):
        continue                     # used only in the anaesthetic comparison
    print(f"--- {name}", flush=True)
    sd, units, b, cm = load_dataset(name)
    phy = d['phy']
    sRate = b[next(iter(b))]['sRate']
    quiet = contextlib.redirect_stdout(io.StringIO())

    # Figure 1: depth heatmap
    with contextlib.redirect_stdout(io.StringIO()):
        r = compute_depth_rate_timecourse(sd, cm, b, condition_order=('baseline', 'post_injury'))
    fig, _ = plot_depth_rate_timecourse(r, title=name + TAG)
    save(fig, f"heatmap_{slug(name)}")
    fig, _ = plot_binned_raster(sd, cm, b, title=name + TAG)
    save(fig, f"raster_{slug(name)}")

    # Unit modulation + depth zones
    with contextlib.redirect_stdout(io.StringIO()):
        mod = compute_unit_modulation(sd, cm, b, dataset=name)
    y = np.load(phy / 'channel_positions.npy')[:, 1]
    labels = THIRDS if name in THREE_ZONE else HALVES
    mod['zone'], _ = assign_depth_zones(mod['depth'], (y.min(), y.max()), labels)
    fig, _ = plot_unit_modulation(mod, title=name + TAG, zone_col='zone', zone_order=ZONE_ORDER)
    save(fig, f"modulation_{slug(name)}")
    mods.append(mod)

    # Waveform stability examples
    st, sc = np.load(phy / 'spike_times.npy').ravel(), np.load(phy / 'spike_clusters.npy').ravel()
    amps = np.load(phy / 'amplitudes.npy').ravel()
    mod_sel = mod.copy()
    mod_sel.attrs = mod.attrs
    mod_sel['amplitude'] = mod_sel['cluster_id'].map(pd.Series(amps).groupby(sc).median())
    picks = select_example_units(mod_sel, sd, sRate)
    imec = next(p for p in phy.parents if p.name.endswith('_imec0'))   # folder holding the CatGT file
    bin_path = next(imec.glob('*_tcat.imec0.ap.bin'))
    pos = np.load(phy / 'channel_positions.npy')
    ch = units.set_index('cluster_id')['ch']
    offset = time_offset_sec(name)          # seconds from file start to t = 0
    shift = int(round(offset * sRate))
    spikes = {cid: ud['spike_times'] + shift for u in sd.values() for cid, ud in u.items()}
    examples = []
    for _, row in picks.iterrows():
        chans = nearest_channels(int(ch[row.cluster_id]), pos, n=6)
        wf = extract_condition_waveforms(bin_path, spikes[row.cluster_id],
                                         {'baseline': [(s + offset, e + offset) for s, e in mod.attrs['baseline_windows']],
                                          'post': [(s + offset, e + offset) for s, e in mod.attrs['post_windows']]}, chans)
        examples.append(dict(cluster_id=row.cluster_id, category=row.category,
                             baseline_rate_hz=row.baseline_rate_hz, post_rate_hz=row.post_rate_hz,
                             depth=row.depth, zone=row.zone, positions=pos[chans], waveforms=wf,
                             similarity=waveform_similarity(wf['baseline'].mean(0), wf['post'].mean(0))))
    fig, _ = plot_waveform_stability(examples, title=f"{name}{TAG}: waveform stability across injury")
    save(fig, f"waveforms_{slug(name)}")

    # Probe drift
    so = phy if (phy / 'ops.npy').exists() else phy.parent / 'sorting' / 'sorter_output'
    inj = cm['post_injury'][0][0]
    ops = np.load(so / 'ops.npy', allow_pickle=True).item()
    first = int(round(offset / (ops['batch_size'] / ops['fs'])))   # first batch at t = 0
    ops = dict(ops, dshift=np.asarray(ops['dshift'])[first:])
    fig, ax = plot_sorter_drift(ops, gate_boundaries=b, events={'injury': inj}, split_time=inj,
                                title=f"{name}{TAG}: estimated probe drift (Kilosort 4)")
    ax.set_xlim(0, cm['post_injury'][-1][1] / 60)                 # no drug period
    save(fig, f"drift_{slug(name)}")

    # State space
    with contextlib.redirect_stdout(io.StringIO()):
        traj = compute_trajectory_pca(sd, cm, b, bin_size=10.0,
                                      condition_order=['baseline', 'post_injury'],
                                      min_firing_rate=0.1, log_offset=0.1)
    fig, _ = plot_state_space(traj, mod, title=name + TAG)
    save(fig, f"statespace_{slug(name)}")

# Group figures: 005 (single shank) is excluded from all pooling
GROUP_EXCLUDE = {'005'}
group = pd.concat([m for m in mods if m['dataset'].iat[0] not in GROUP_EXCLUDE], ignore_index=True)
group.attrs = mods[0].attrs
order = [n for n, d in DATASETS.items() if n not in GROUP_EXCLUDE and not d.get('baseline_only')]
fig, _ = plot_unit_modulation(group, title="001–004 pooled" + TAG, zone_col='zone', zone_order=ZONE_ORDER)
save(fig, "modulation_pooled")
fig, _ = plot_modulation_summary(group, dataset_order=order)
save(fig, "modulation_summary")
fig, _ = plot_modulation_summary(group, dataset_order=order, group_col='zone', group_order=ZONE_ORDER,
                                 show_pooled=True, stats=test_zone_modulation(group),
                                 title='001–004: intermediate (top half) vs deep (bottom half)' + TAG)
save(fig, "zones_4shank")
print("done", flush=True)

# Baseline activity by anaesthetic (edit ANESTHETIC_GROUPS as recordings are added)
from spine_np.analysis import compute_baseline_activity
from spine_np.plotting import plot_baseline_activity_comparison
ANESTHETIC_GROUPS = {'Urethane': ['001', '004'], 'Isoflurane': ['003', '006', '007']}
acts = []
for ds in [d for m in ANESTHETIC_GROUPS.values() for d in m]:
    sd, _, b, cm = load_dataset(ds)
    acts.append(compute_baseline_activity(sd, cm, b, dataset=ds))
act = pd.concat(acts, ignore_index=True)
act.attrs = acts[0].attrs
fig, _ = plot_baseline_activity_comparison(act, ANESTHETIC_GROUPS, title="Baseline activity by anaesthetic" + TAG)
save(fig, "anesthetic_baseline")
