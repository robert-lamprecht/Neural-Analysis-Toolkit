# Preliminary analysis: handoff (2026-10-01)

Read this at the start of a new session to continue the preliminary-figure work.

## Data
- All recordings: `D:\Rob\Preliminary Datasets`. **`NAMING_CONVENTIONS.txt` there is the authoritative map**
  of IDs 001–007 → mouse, folder, anaesthetic, gates and conditions.
- 001 Leviticus, 002 Stimmy, 003 Peach, 004 MCER_009, 005 Aqua (full pipeline);
  006 Wave, 007 Tangerine (baseline only, anaesthetic comparison only).
- Pooled/group figures use **001–004 only** (005 is single-shank; 006/007 are baseline-only).
- 004: t = 0 at the start of g2, baseline = g2 + g3, injury = g4; g0, g1 and g5 are ignored.
- Time axes keep the real gaps between gates. Never collapse them.
- Curation: 003, 006 and 007 are hand-curated in Phy (their analysis folder is `imec0_sglxsort\sorting\sorter_output`).
  004 and 005 still need curation; the user is re-sorting 004 on g2 onward.

## Published pages (private claude.ai artifacts)
- Good + MUA: https://claude.ai/artifact/PngXLgURSmH2xdJQc5gAhi (built from `figures/presentation/`)
- Good units only: https://claude.ai/artifact/FtPgAeXMN9b125iSb5JsZ8 (built from `figures/presentation_good_only/`)
- Each page's `index.html` sits in its folder; republish with the Artifact tool, passing the URL above.

## Scripts (`scripts/preliminary/`)
| Script | Does |
|---|---|
| `registry.py` | Dataset list (paths, gate → condition maps, `time_zero_gate`, `baseline_only`) and `load_dataset()`. Unit type comes from env `SPINE_UNIT_TYPE` (`good_and_mua` default, or `good`). |
| `make_all.py <outdir>` | Regenerates every figure for one page (heatmaps, rasters, modulation + pies, zones, waveform examples, drift, state space, anaesthetic chart). |
| `group_figs.py <outdir>` | Redraws only the pooled 001–004 figures. |
| `stab_run.py 001,002` | Waveform-stability distribution + examples for both pages (writes `figures/waveform_stability_<id>.csv`). |
| `run_pooled.py <outdir>` | Population-rate depth heatmaps (good units). |
| `make_nb.py` | Rebuilds `notebooks/Preliminary_Analysis.ipynb` (finalized figures only). |
| `sort_only.py <config.yaml>` | CatGT + Kilosort 4 only, with no metrics and no UnitRefine; the output opens directly in Phy. |
| `scan_zeros.py` | Checks raw .bin files for zeroed data (bad 2026-03-09 copies). |

Run them from the repo root with `PYTHONPATH=scripts/preliminary`, using the **spine_np_env** Python. From a
non-activated shell, put the env's `Library/bin` etc. on PATH first; otherwise matplotlib crashes (0xc06d007f).

## Functions added to `spine_np` (uncommitted)
- analysis/firing_rate.py: `compute_depth_rate_timecourse` (log2fc; agg median/mean/**pooled**),
  `compute_unit_modulation`, `assign_depth_zones`, `test_zone_modulation`, `compute_baseline_activity`;
  `compute_trajectory_pca` gained `log_offset`.
- analysis/waveforms.py (new): `select_example_units`, `extract_condition_waveforms`, `footprint_channels`,
  `compute_waveform_stability` (r_peak, r, amp_ratio, optional references).
- conditions.py: `parse_gate_boundaries(ref_gate=)`, auto-detected from the CatGT folder.
- plotting: `plot_depth_rate_timecourse`, `plot_binned_raster`, `plot_unit_modulation` (with zone pies),
  `plot_modulation_summary`, `plot_sorter_drift`, `plot_state_space`, `plot_baseline_activity_comparison`,
  `plot_waveform_stability` (true probe layout), `plot_waveform_stability_summary`.

## Open items
- Good vs good + MUA: undecided; the pooled up/down result flips depending on the choice. Decide after 004 is curated.
- Population-rate heatmap: bands with a few spikes/s at baseline saturate. Proposed raising `min_band_rate` (e.g. 10).
- Waveform examples: offered to mark the largest channel (the one r and the amplitude ratio use).
- Anaesthetic for 002 and 005 is unknown ("(fill in)" in NAMING_CONVENTIONS.txt).
- 004: re-sort and curate, then regenerate both pages. 005: curate.
- The waveform-stability figure covers 001 and 002 only (the user's choice).
- All the `spine_np` code changes above are uncommitted.
