"""Redraw only the pooled / group figures (001-004)."""
import sys, io, contextlib, warnings
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np, pandas as pd
warnings.filterwarnings("ignore")
from registry import DATASETS, load_dataset, UNIT_TYPE
from spine_np.analysis import compute_unit_modulation, assign_depth_zones, test_zone_modulation
from spine_np.plotting import plot_unit_modulation, plot_modulation_summary
OUT = sys.argv[1]
TAG = ' · good units only' if UNIT_TYPE == 'good' else ''
ZONE_ORDER = ['shallow', 'intermediate', 'deep']
order = [n for n, d in DATASETS.items() if n != '005' and not d.get('baseline_only')]
mods = []
for name in order:
    sd, _, b, cm = load_dataset(name)
    with contextlib.redirect_stdout(io.StringIO()):
        m = compute_unit_modulation(sd, cm, b, dataset=name)
    y = np.load(DATASETS[name]['phy'] / 'channel_positions.npy')[:, 1]
    m['zone'], _ = assign_depth_zones(m['depth'], (y.min(), y.max()), ('deep', 'intermediate'))
    mods.append(m)
group = pd.concat(mods, ignore_index=True); group.attrs = mods[0].attrs
def save(fig, stem):
    fig.savefig(f"{OUT}/{stem}.png", dpi=110, bbox_inches="tight"); plt.close(fig)
fig, _ = plot_unit_modulation(group, title="001–004 pooled" + TAG, zone_col='zone', zone_order=ZONE_ORDER); save(fig, "modulation_pooled")
fig, _ = plot_modulation_summary(group, dataset_order=order); save(fig, "modulation_summary")
fig, _ = plot_modulation_summary(group, dataset_order=order, group_col='zone', group_order=ZONE_ORDER, show_pooled=True,
                                 stats=test_zone_modulation(group),
                                 title='001–004: intermediate (top half) vs deep (bottom half)' + TAG); save(fig, "zones_4shank")
print(UNIT_TYPE, "rows:", order, "| pooled n =", (group.category != 'inactive').sum())
