"""Waveform stability with active channels: all-unit distributions + examples.

Computes stability once on good+MUA units, then draws figures for both pages
(good+MUA, and good-only by filtering on the Phy label).
usage: stab_run.py <names comma-separated|all>
"""
import sys, io, contextlib, time, warnings
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np, pandas as pd
warnings.filterwarnings("ignore")
from registry import DATASETS, load_dataset, time_offset_sec
from spine_np.analysis import (compute_unit_modulation, select_example_units,
                               extract_condition_waveforms, waveform_similarity,
                               compute_waveform_stability, footprint_channels)
from spine_np.analysis.waveforms import _channels_within
from spine_np.plotting import plot_waveform_stability, plot_waveform_stability_summary

FIG = r"C:\Users\RobLamp\SpineNpAnalysis\figures"
PAGES = {'good_and_mua': (FIG + r"\presentation", ''),
         'good': (FIG + r"\presentation_good_only", ' · good units only')}
names = [n for n, d in DATASETS.items() if not d.get('baseline_only')] if sys.argv[1] == 'all' else sys.argv[1].split(',')

for name in names:
    t0 = time.time()
    d = DATASETS[name]
    sd, units, b, cm = load_dataset(name, unit_type='good_and_mua')
    sRate = b[next(iter(b))]['sRate']
    with contextlib.redirect_stdout(io.StringIO()):
        mod = compute_unit_modulation(sd, cm, b, dataset=name)
    phy = d['phy']
    imec = next(p for p in phy.parents if p.name.endswith('_imec0'))
    bin_path = next(imec.glob('*_tcat.imec0.ap.bin'))
    pos = np.load(phy / 'channel_positions.npy')
    peak = units.set_index('cluster_id')['ch'].to_dict()
    label = units.set_index('cluster_id')['group'].to_dict()
    offset = time_offset_sec(name)
    windows = {'baseline': mod.attrs['baseline_windows'], 'post': mod.attrs['post_windows']}

    stab = compute_waveform_stability(bin_path, sd, peak, pos, windows,
                                      time_offset_sec=offset, references=False, dataset=name)
    stab['group'] = stab['cluster_id'].map(label)
    stab.to_csv(f"{FIG}\\waveform_stability_{name}.csv", index=False)

    st, sc = np.load(phy / 'spike_times.npy').ravel(), np.load(phy / 'spike_clusters.npy').ravel()
    amps = pd.Series(np.load(phy / 'amplitudes.npy').ravel()).groupby(sc).median()

    for utype, (out, tag) in PAGES.items():
        keep = stab if utype == 'good_and_mua' else stab[stab['group'] == 'good']
        keep.attrs = stab.attrs
        fig, _ = plot_waveform_stability_summary(keep, title=f"{name}{tag}: waveform similarity across injury, all units")
        fig.savefig(f"{out}\\waveform_dist_{name}.png", dpi=110, bbox_inches="tight"); plt.close(fig)

        # Examples, same selection rule as before, now on active channels
        m = mod if utype == 'good_and_mua' else mod[mod['cluster_id'].map(label) == 'good']
        m = m.copy(); m.attrs = mod.attrs
        m['amplitude'] = m['cluster_id'].map(amps)
        with contextlib.redirect_stdout(io.StringIO()):
            picks = select_example_units(m, sd, sRate)
        shift = int(round(offset * sRate))
        win_file = {'baseline': [(s + offset, e + offset) for s, e in windows['baseline']],
                    'post': [(s + offset, e + offset) for s, e in windows['post']]}
        examples = []
        for _, row in picks.iterrows():
            spk = next(ud['spike_times'] for sh in sd.values() for c, ud in sh.items() if c == row.cluster_id) + shift
            cand = _channels_within(int(peak[row.cluster_id]), pos, 100.0)
            wf = extract_condition_waveforms(bin_path, spk, win_file, cand)
            chans, sel = footprint_channels(wf['baseline'].mean(0), cand, pos, 3)
            wf = {'baseline': wf['baseline'][:, sel], 'post': wf['post'][:, sel], 't_ms': wf['t_ms']}
            mb, mp = wf['baseline'].mean(0), wf['post'].mean(0)
            examples.append(dict(cluster_id=row.cluster_id, category=row.category,
                                 baseline_rate_hz=row.baseline_rate_hz, post_rate_hz=row.post_rate_hz,
                                 depth=row.depth, positions=pos[chans], waveforms=wf,
                                 similarity=waveform_similarity(mb[0], mp[0]),
                                 amp_ratio=np.ptp(mp[0]) / np.ptp(mb[0])))
        fig, _ = plot_waveform_stability(examples, title=f"{name}{tag}: waveform stability across injury")
        fig.savefig(f"{out}\\waveforms_{name}.png", dpi=110, bbox_inches="tight"); plt.close(fig)

    good = stab[stab['group'] == 'good']
    print(f"{name}: {len(stab)} units ({len(good)} good) | median r {stab.r.median():.2f} "
          f"(single channel {stab.r_peak.median():.2f}) | "
          f"median amp ratio {stab.amp_ratio.median():.2f} | {time.time() - t0:.0f} s", flush=True)
