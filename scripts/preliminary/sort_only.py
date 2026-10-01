"""Run only CatGT + Kilosort 4 for an sglx-sort config, then stop.

Skips the analyzer / quality metrics / UnitRefine / Phy export. The Kilosort
output (imec{probe}_sglxsort/sorting/sorter_output) opens directly in Phy.
Output paths match the full pipeline, so `sglx-sort run` can resume later.
"""
import sys
from sglx_sort.config import PipelineConfig
from sglx_sort import catgt, sort

load = getattr(PipelineConfig, "from_yaml", None) or getattr(PipelineConfig, "load")
cfg = load(sys.argv[1])
cfg.validate()
for run in cfg.runs:
    if cfg.catgt.run:
        catgt.run_catgt(cfg.catgt, run, cfg.npx_directory, cfg.catgt_dest)
    for probe in run.probes:
        probe_dir = catgt.catgt_probe_dir(cfg.catgt_dest, run, probe)
        ks_dir = probe_dir / f"imec{probe}_sglxsort" / "sorting"
        recording = sort.load_probe_recording(probe_dir, probe)
        sort.run_kilosort4(recording, ks_dir, cfg.ks4)
        print(f"[sort-only] done: {ks_dir / 'sorter_output'}", flush=True)
