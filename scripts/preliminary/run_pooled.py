"""Depth heatmaps with population (pooled) rate, good units only, 001-005."""
import sys, io, contextlib, warnings
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np
warnings.filterwarnings("ignore")
from registry import DATASETS, load_dataset
from spine_np.analysis import compute_depth_rate_timecourse
from spine_np.plotting import plot_depth_rate_timecourse

OUT = sys.argv[1]
for name, d in DATASETS.items():
    if d.get('baseline_only'):
        continue
    sd, _, b, cm = load_dataset(name, unit_type='good')
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        r = compute_depth_rate_timecourse(sd, cm, b, condition_order=('baseline', 'post_injury'),
                                          agg='pooled')
    base = r['values'][:, r['bin_condition'] == 'baseline']
    post = r['values'][:, r['bin_condition'] == 'post_injury']
    print(f"{name}: baseline median {np.nanmedian(base):+.2f}, post median {np.nanmedian(post):+.2f} | "
          f"band baseline rates {np.round(r['band_baseline_hz'][~np.isnan(r['band_baseline_hz'])]).astype(int).tolist()} | "
          + buf.getvalue().strip().replace('\n', ' | '))
    fig, _ = plot_depth_rate_timecourse(r, title=f"{name} · population rate · good units only")
    fig.savefig(f"{OUT}/heatmap_pooled_{name}.png", dpi=110, bbox_inches="tight")
    plt.close(fig)
