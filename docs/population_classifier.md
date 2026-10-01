# Cross-animal population-state classifier

`spine_np/analysis/classify.py`

Answers one question: **is there a population-activity signature of spinal
injury that generalises across animals?** It trains a classifier on some
animals and tests whether it can label the injury state (baseline vs
post-injury) of a *different* animal it has never seen.

---

## The three ideas that shape everything

1. **Identity-free features.** Neurons don't correspond across animals — there
   is no "unit 37" shared between animal A and B, and they don't even have the
   same number of units. So every feature is a *population summary* that means
   the same thing regardless of which neurons were recorded (mean pairwise
   correlation, fraction of silent units, effective dimensionality, …). That's
   what makes a vector from animal A comparable to one from animal B.

2. **Leave-one-animal-out (LOAO).** Bins from the same animal are highly
   correlated, so random cross-validation gives fake >95 % accuracy that only
   reflects *animal recognition*. The honest test holds out an entire animal.
   **The effective sample size for the generalisation claim is the number of
   animals (~8), not the number of bins.**

3. **The time confound.** Baseline is always the earlier gate (g0), injury the
   later gate (g1), so elapsed recording time is perfectly confounded with
   injury. Drift, settling, and anaesthesia all trend monotonically and can
   masquerade as injury signal. Two controls guard against this (drift floor +
   permutation null); an injury result is only believable once it clears them.

---

## Pipeline

```
per animal (loaded with your existing data_loading + conditions helpers)
    shanks_data + condition_map + gate_boundaries
          │  featurize_animal()          ← cut into 30 s bins, describe each bin
          ▼
    bin × feature table  (+ label, animal_id, condition, bin_center_sec)
          │  build_dataset()             ← stack all animals
          ▼
    X, y, groups(animal), feature_cols, meta
          │  run_loao()                  ← LeaveOneGroupOut over animals
          ▼
    per-animal AUC/accuracy, pooled AUC, mean injury axis
          ├─ drift_control()       baseline-early vs baseline-late floor
          ├─ permutation_null()    within-animal shuffled chance level
          └─ project_onto_axis()   every bin's position on the injury axis
```

---

## The pieces

| Function | Role |
|---|---|
| `featurize_animal(...)` | One animal → a labelled `bin × feature` table. Bins each condition into `bin_size`-s windows and computes the population features. Same data contract as `compute_trajectory_pca`: pass the **un-split** `shanks_data` (samples from g0), the `condition_map` (seconds from g0), and `gate_boundaries`. |
| `build_dataset(...)` | Stack all animals into `X, y, groups, feature_cols, meta`. Drops NaN rows, prints per-animal class balance. |
| `feature_columns(families)` | Pick a feature subset for ablations, e.g. `feature_columns(['rate','sync'])`. |
| `default_models(n_pca=4)` | The bake-off: `logreg_l2`, `logreg_l1`, `lda` (shrinkage), `qda`, `gnb`. Each is a Pipeline with a per-fold `StandardScaler` so nothing leaks. |
| `run_loao(...)` | LeaveOneGroupOut over animals. Returns per-animal AUC/accuracy, pooled AUC, the mean linear **injury axis**, and every held-out prediction. |
| `summarise_loao(res)` | Prints the ranked model table and the top axis features. |
| `drift_control(feats)` | The floor: classify **early vs late baseline** bins. Your injury AUC must beat this. |
| `permutation_null(...)` | Shuffle labels *within* each animal, rerun LOAO → the true chance level + a p-value. |
| `project_onto_axis(X, meta, axis)` | Project every bin onto the injury axis so you can overlay all animals' trajectories. |
| `plot_loao(res, drift, null)` | Per-animal AUC bars with the drift floor and null band drawn in. |

---

## Feature families

Grouped so a whole family can be dropped for an ablation ("which family is
*necessary*?").

- **`rate`** — shape of the per-unit firing-rate distribution: `rate_mean`,
  `rate_median`, `rate_std`, `rate_cv`, `rate_skew`, `log_rate_mean`,
  `frac_silent`, `frac_active`. (`rate_cv` and `frac_silent` are usually the
  most injury-sensitive.)
- **`sync`** — coordination between units, from fine sub-binned counts:
  `mean_pairwise_corr`, `frac_pos_pairs`, `dim_fraction` (effective
  dimensionality as a fraction of units — normalised so it transfers across
  yields), `frac_var_pc1`.
- **`temporal`** — spike-train irregularity averaged over units: `mean_cv2`,
  `mean_burst_index`.
- **`aggregate`** — absolute totals `total_rate`, `n_active_units`. These are
  **yield-dependent** and therefore the least transferable across animals —
  kept separable so you can ablate them first.

---

## Recipe

```python
from spine_np.data_loading import load_spikes
from spine_np.conditions import parse_gate_boundaries, build_condition_map
from spine_np.analysis import classify as clf

# --- 1. featurize each animal -------------------------------------------------
# one entry per animal: (animal_id, phy_dir, parent_dir, recording_name)
animals = [
    ('Stimmy', r'D:\Rob\Spinal_Shock\Stimmy_20251003\...\imec0_ks4',
               r'D:\Rob\Spinal_Shock\Stimmy_20251003', 'Stimmy_20251003'),
    # ... add the rest
]

feats = {}
for animal_id, phy_dir, parent_dir, rec_name in animals:
    gb = parse_gate_boundaries(parent_dir, rec_name)      # g0, g1, ...
    cm = build_condition_map(gb, conditions={0: 'baseline', 1: 'post_injury'})
    shanks_data, _ = load_spikes(phy_dir, type='good_and_mua')
    feats[animal_id] = clf.featurize_animal(
        shanks_data, cm, gb, animal_id=animal_id, bin_size=30.0,
        label_map={'baseline': 0, 'post_injury': 1})

# --- 2. build the dataset and run LOAO ---------------------------------------
X, y, groups, cols, meta = clf.build_dataset(feats)
results = clf.run_loao(X, y, groups, cols)
clf.summarise_loao(results)

# --- 3. controls -------------------------------------------------------------
drift = clf.drift_control(feats)                                   # time floor
null  = clf.permutation_null(X, y, groups, cols, n_permutations=200)

# --- 4. interpret ------------------------------------------------------------
axis = results['mean_axis']['logreg_l2']          # the injury direction
proj = clf.project_onto_axis(X, meta, axis)       # every bin along that axis
clf.plot_loao(results, drift=drift, null=null)
```

Ablation (does the signal survive without the yield-dependent totals?):

```python
cols_rs = clf.feature_columns(['rate', 'sync'])
Xr, yr, gr, cr, mr = clf.build_dataset(feats, feature_cols=cols_rs)
clf.summarise_loao(clf.run_loao(Xr, yr, gr, cr))
```

---

## How to read the result

A believable "generalisable injury state exists" claim needs **all** of:

- `run_loao` **mean held-out AUC** well above 0.5, and consistent across
  animals (check `results['per_animal']` — a couple of near-chance animals is
  fine and biologically interesting; most near chance is not).
- **Above the drift floor** — `results` mean AUC > `drift['floor_auc']`.
  If the drift floor is already high, time alone is separable and you can't
  attribute the injury AUC to injury.
- **Above the permutation null** — `null['p_value']` small (e.g. < 0.01). The
  null is usually not centred on 0.5 once bins are unbalanced, which is exactly
  why you compute it rather than assuming chance = 0.5.

Then interpret the axis:

- The **linear weight vector** (`logreg_l2` / `lda`) names the population
  variables that define injury (e.g. *synchrony ↑, dimensionality ↓, rate
  redistributed*). Individual weights are unstable when features are correlated
  — trust the **L1 sparse axis** and **family ablations** for "which family is
  necessary", not the raw magnitudes.
- If **`lda` and `logreg` agree** on direction and score, the axis is stable.
- If **`qda`/`gnb` beat the linear models**, injury also changes the *spread /
  shape* of the population state, not only its mean — a stronger claim
  (population *destabilisation*), licensed only when quadratic actually wins.
- `project_onto_axis` overlaid across animals shows whether injury displaces
  every animal along the *same* shared direction — that's the summary figure.

---

## What this design can and cannot say

**Supports:** a shared, low-dimensional, cross-animal population signature of
injury (the headline); its direction and which population variables define it;
between-animal heterogeneity; whether injury shifts the *mean* vs the *spread*
of population states; the within-post-injury trajectory over time.

**Cannot say:** causation (time is confounded — the controls bound it but don't
remove it); single-neuron or cell-type mechanism (features are identity-free by
design); anatomical localisation (needs cross-animal depth alignment, not yet
included); anything about generalisation beyond this cohort — the claim's N *is*
the animal count.

---

## Knobs worth trying

- `bin_size` — 30 s default. Smaller → more samples but noisier `sync`
  estimates; larger → stabler but fewer samples.
- `load_spikes(type=...)` — `'good_and_mua'` (default here; MUA improves
  synchrony estimates) vs `'good'` (cleaner). Test sensitivity both ways.
- `corr_bin_ms` — sub-bin for correlation/dimensionality (50 ms default).
- Feature ablations via `feature_columns([...])` — the honest test of which
  population property carries the injury signal.
```
