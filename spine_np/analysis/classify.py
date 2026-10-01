"""Cross-animal classification of population state: baseline vs post-injury.

Overview
========
This module answers one question: **is there a population-activity signature of
spinal injury that generalises across animals?**  It does so by turning each
animal's sorted spiking into a stack of short time-bins, describing every bin
with a small set of *identity-free* population features, and then asking whether
a classifier trained on some animals can label the injury state of a *different*
animal it has never seen.

Why "identity-free" features
----------------------------
Neurons do not correspond across animals — animal A's unit 37 is not animal B's
unit 37, and the two recordings do not even contain the same number of units.
So we cannot use a feature vector indexed by unit.  Every feature here is a
*population summary* that means the same thing regardless of which neurons were
recorded (e.g. "mean pairwise correlation", "fraction of silent units",
"effective dimensionality").  That is what makes a vector from animal A
comparable to a vector from animal B.

Why leave-one-animal-out (LOAO)
-------------------------------
Within one animal, neighbouring time-bins are highly correlated, so a classifier
can trivially memorise "this looks like animal B's baseline".  Ordinary random
cross-validation therefore reports fake >95% accuracy that only reflects
*animal recognition*, not *injury detection*.  The honest test is to hold out an
entire animal: train on the rest, predict every bin of the held-out animal.  The
per-animal held-out score is the actual measure of generalisation, and the
effective sample size for that claim is the **number of animals**, not the
number of bins.

The confound you must respect
-----------------------------
Baseline is always the earlier gate (g0) and post-injury the later gate (g1), so
*elapsed recording time is perfectly confounded with injury*.  Slow electrode
drift, settling, and anaesthesia depth all trend monotonically and can masquerade
as an injury signal.  Two guards are built in:

* :func:`drift_control` — can we separate *early-baseline* bins from
  *late-baseline* bins?  If yes, that AUC is the drift floor the injury model
  must beat.
* :func:`permutation_null` — shuffle the labels *within each animal* and rerun
  the whole LOAO.  This gives the chance level for the exact class structure you
  have, which is not 0.5 once bins are unbalanced.

Pipeline at a glance
--------------------
::

    per animal (loaded via data_loading + conditions):
        shanks_data + condition_map + gate_boundaries
              │
              ▼   featurize_animal()
        bin×feature DataFrame  (+ label, animal_id, condition, bin_center_sec)
              │
              ▼   build_dataset()   [stack all animals]
        X (n_bins_total × n_features), y, groups(animal), feature_cols
              │
              ▼   run_loao()        [LeaveOneGroupOut over animals]
        per-animal AUC/accuracy, pooled AUC, mean linear axis
              │
              ├─  drift_control()      baseline-early vs baseline-late floor
              ├─  permutation_null()   within-animal shuffled chance level
              └─  project_onto_axis()  every bin's position on the injury axis

Typical use
-----------
::

    from spine_np.data_loading import load_spikes
    from spine_np.conditions import (parse_gate_boundaries, build_condition_map,
                                      filter_spikes_by_condition)
    from spine_np.analysis import classify as clf

    feats = {}
    for animal_id, phy_dir, parent_dir, rec_name in animals:
        gb  = parse_gate_boundaries(parent_dir, rec_name)
        cm  = build_condition_map(gb, conditions={0: 'baseline', 1: 'post_injury'})
        shanks_data, _ = load_spikes(phy_dir, type='good_and_mua')
        feats[animal_id] = clf.featurize_animal(
            shanks_data, cm, gb, animal_id=animal_id, bin_size=30.0,
            label_map={'baseline': 0, 'post_injury': 1})

    X, y, groups, cols, meta = clf.build_dataset(feats)
    results = clf.run_loao(X, y, groups, feature_cols=cols)
    clf.summarise_loao(results)

    null = clf.permutation_null(X, y, groups, cols, n_permutations=200)
    drift = clf.drift_control(feats)     # baseline-early vs baseline-late floor

Notes on the data contract
--------------------------
``featurize_animal`` mirrors :func:`spine_np.analysis.compute_trajectory_pca`:
it consumes the *un-split* ``shanks_data`` (spike times in **samples from the g0
start**) together with a ``condition_map`` (windows in **seconds from g0**) and
``gate_boundaries`` (for the sampling rate).  It bins inside each condition's
windows itself, so you do **not** pass it the output of
``filter_spikes_by_condition``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.discriminant_analysis import (
    LinearDiscriminantAnalysis,
    QuadraticDiscriminantAnalysis,
)
from sklearn.naive_bayes import GaussianNB
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.metrics import roc_auc_score, accuracy_score


# ===========================================================================
# 1. FEATURE EXTRACTION
# ===========================================================================
#
# Each animal's two conditions are cut into `bin_size`-second bins.  Every bin
# becomes one labelled sample described by the features below.  Features are
# grouped into FAMILIES so an entire family can be dropped for an ablation
# (which family is *necessary* for the classifier to work?).
#
# Family meanings
# ---------------
#   rate      distribution of per-unit firing rates across the population
#   sync      coordination between units (correlation / dimensionality)
#   temporal  spike-train irregularity and bursting, averaged over units
#   aggregate absolute population totals (yield-dependent — least transferable
#             across animals, so kept separable for ablation)
#
# `frac_*`, `*_corr`, `dim_fraction`, `mean_cv2` etc. are ratios or normalised
# quantities and therefore transfer across animals with different unit yields.
# Absolute counts (`total_rate`, `n_active_units`) are placed in `aggregate`
# precisely because they do not, and you will usually ablate them first.

FEATURE_FAMILIES = {
    'rate': [
        'rate_mean', 'rate_median', 'rate_std', 'rate_cv',
        'rate_skew', 'log_rate_mean', 'frac_silent', 'frac_active',
    ],
    'sync': [
        'mean_pairwise_corr', 'frac_pos_pairs', 'dim_fraction', 'frac_var_pc1',
    ],
    'temporal': [
        'mean_cv2', 'mean_burst_index',
    ],
    'aggregate': [
        'total_rate', 'n_active_units',
    ],
}

#: Flat, ordered list of every feature name this module produces.
ALL_FEATURES = [f for fam in FEATURE_FAMILIES.values() for f in fam]


def feature_columns(families=None):
    """Return the feature names belonging to the requested families.

    Parameters
    ----------
    families : list[str] or None
        Subset of ``FEATURE_FAMILIES`` keys.  ``None`` (default) returns every
        feature.  Use this to build an ablated feature set, e.g.
        ``feature_columns(['rate', 'sync'])`` to drop the temporal and
        aggregate families.

    Returns
    -------
    list[str]
    """
    if families is None:
        return list(ALL_FEATURES)
    cols = []
    for fam in families:
        if fam not in FEATURE_FAMILIES:
            raise KeyError(f"Unknown feature family '{fam}'. "
                           f"Choose from {list(FEATURE_FAMILIES)}.")
        cols.extend(FEATURE_FAMILIES[fam])
    return cols


def _rate_features(rates):
    """Family ``rate`` — shape of the per-unit firing-rate distribution.

    Parameters
    ----------
    rates : ndarray, shape (n_units,)
        Firing rate (Hz) of every recorded unit in this bin.

    Returns
    -------
    dict
        The eight ``rate`` features.  ``rate_cv`` (across-unit heterogeneity)
        and ``frac_silent`` are usually the most injury-sensitive members.
    """
    n = len(rates)
    active = rates > 0.1                       # 0.1 Hz = "meaningfully firing"
    mean = float(np.mean(rates)) if n else np.nan
    std = float(np.std(rates)) if n else np.nan
    return {
        'rate_mean':     mean,
        'rate_median':   float(np.median(rates)) if n else np.nan,
        'rate_std':      std,
        'rate_cv':       (std / mean) if mean > 0 else np.nan,
        'rate_skew':     float(stats.skew(rates)) if n > 2 else np.nan,
        'log_rate_mean': float(np.mean(np.log(rates + 1e-3))) if n else np.nan,
        'frac_silent':   float(np.mean(~active)) if n else np.nan,
        'frac_active':   float(np.mean(active)) if n else np.nan,
    }


def _sync_features(counts):
    """Family ``sync`` — inter-unit coordination and effective dimensionality.

    Correlations and dimensionality are estimated from a matrix of spike counts
    in fine sub-bins (see ``corr_bin_ms`` in :func:`featurize_animal`).  Units
    with no variance in this bin (silent, or a single spike) carry no
    correlation information and are excluded from the estimate.

    Parameters
    ----------
    counts : ndarray, shape (n_units, n_subbins)
        Spike counts per unit per sub-bin within this bin.

    Returns
    -------
    dict
        ``mean_pairwise_corr``
            Mean Pearson correlation over all valid unit pairs.  Rises when the
            population becomes more coordinated (a common injury signature).
        ``frac_pos_pairs``
            Fraction of unit pairs with positive correlation.
        ``dim_fraction``
            Participation ratio ``(Σλ)² / Σλ²`` of the covariance divided by the
            number of contributing units → **effective dimensionality as a
            fraction of the population** (0→1).  Falls when activity collapses
            onto a shared mode.  Normalising by unit count is what makes this
            comparable across animals with different yields.
        ``frac_var_pc1``
            Fraction of covariance captured by the leading eigenvalue — the
            complementary "how one-dimensional is the population" view.
    """
    nan = {'mean_pairwise_corr': np.nan, 'frac_pos_pairs': np.nan,
           'dim_fraction': np.nan, 'frac_var_pc1': np.nan}
    if counts.shape[1] < 3:                    # need a few sub-bins for variance
        return dict(nan)

    var = counts.var(axis=1)
    valid = var > 0                            # drop units constant in this bin
    C = counts[valid]
    n_valid = C.shape[0]
    if n_valid < 2:
        return dict(nan)

    # --- pairwise correlation ---
    corr = np.corrcoef(C)                      # (n_valid, n_valid)
    iu = np.triu_indices(n_valid, k=1)         # upper triangle, no diagonal
    pair_corr = corr[iu]
    pair_corr = pair_corr[np.isfinite(pair_corr)]

    # --- covariance spectrum → effective dimensionality ---
    cov = np.cov(C)
    eig = np.linalg.eigvalsh(cov)
    eig = eig[eig > 0]
    if eig.size and eig.sum() > 0:
        pr = (eig.sum() ** 2) / np.sum(eig ** 2)      # participation ratio
        dim_fraction = float(pr / n_valid)
        frac_var_pc1 = float(eig.max() / eig.sum())
    else:
        dim_fraction = np.nan
        frac_var_pc1 = np.nan

    return {
        'mean_pairwise_corr': float(np.mean(pair_corr)) if pair_corr.size else np.nan,
        'frac_pos_pairs':     float(np.mean(pair_corr > 0)) if pair_corr.size else np.nan,
        'dim_fraction':       dim_fraction,
        'frac_var_pc1':       frac_var_pc1,
    }


def _temporal_features(spike_sample_lists, srate, burst_threshold_ms=10.0):
    """Family ``temporal`` — spike-train irregularity, averaged over units.

    Parameters
    ----------
    spike_sample_lists : list[ndarray]
        Spike times (samples) of each unit *within this bin*.
    srate : float
        Sampling rate (Hz), used to convert ISIs to milliseconds.
    burst_threshold_ms : float
        ISIs shorter than this count as within-burst.  Default 10 ms.

    Returns
    -------
    dict
        ``mean_cv2``
            Mean local coefficient of variation
            ``mean(2·|Δ| / Σ)`` over consecutive ISI pairs, averaged across
            units.  ~0 clock-like, ~1 Poisson, >1 bursty.
        ``mean_burst_index``
            Mean fraction of ISIs below *burst_threshold_ms*, averaged across
            units.
    """
    cv2s, bursts = [], []
    thr = burst_threshold_ms
    for spk in spike_sample_lists:
        if len(spk) < 3:
            continue
        isis_ms = np.diff(np.sort(spk)) / srate * 1000.0
        if isis_ms.size >= 2:
            diffs = np.abs(isis_ms[1:] - isis_ms[:-1])
            sums = isis_ms[1:] + isis_ms[:-1]
            good = sums > 0
            if good.any():
                cv2s.append(float(np.mean(2.0 * diffs[good] / sums[good])))
        bursts.append(float(np.mean(isis_ms < thr)))
    return {
        'mean_cv2':         float(np.mean(cv2s)) if cv2s else np.nan,
        'mean_burst_index': float(np.mean(bursts)) if bursts else np.nan,
    }


def _aggregate_features(rates):
    """Family ``aggregate`` — absolute population totals (yield-dependent).

    These depend on how many units the sort happened to yield, so they are the
    *least* transferable across animals and are kept in their own family so you
    can ablate them.  Included because absolute population rate can still carry
    real injury signal within the range each animal spans.

    Parameters
    ----------
    rates : ndarray, shape (n_units,)

    Returns
    -------
    dict
    """
    return {
        'total_rate':     float(np.sum(rates)),
        'n_active_units': int(np.sum(rates > 0.1)),
    }


def featurize_animal(
    shanks_data,
    condition_map,
    gate_boundaries,
    animal_id,
    bin_size=30.0,
    label_map=None,
    corr_bin_ms=50.0,
    min_units=5,
    burst_threshold_ms=10.0,
):
    """Turn one animal's sorted spiking into a labelled bin×feature table.

    Every ``bin_size``-second window inside the conditions named in
    *label_map* becomes one row: a set of identity-free population features plus
    the injury label, the animal id, the condition name, and the bin's centre
    time.  Stacking these rows across animals (via :func:`build_dataset`) gives
    the design matrix the classifiers consume.

    Parameters
    ----------
    shanks_data : dict
        ``{shank: {cluster_id: {'spike_times', 'depth', ...}}}`` from
        :func:`spine_np.data_loading.load_spikes`.  Spike times must be in
        **samples from the g0 start** (the raw Kilosort/Phy timeline), *not*
        the re-zeroed output of ``filter_spikes_by_condition``.
    condition_map : dict
        ``{condition: [(start_sec, end_sec), ...]}`` from
        :func:`spine_np.conditions.build_condition_map`.  Only the conditions
        present in *label_map* are used.
    gate_boundaries : dict
        Output of :func:`spine_np.conditions.parse_gate_boundaries`.  The
        sampling rate is read from ``gate_boundaries[0]['sRate']``.
    animal_id : str
        Identifier stored in the ``animal_id`` column — this is the grouping
        variable for leave-one-animal-out cross-validation, so it **must** be
        unique per animal.
    bin_size : float
        Bin width in seconds.  Larger bins give more stable correlation and
        dimensionality estimates but fewer samples; 30 s is a good default.
        A trailing bin shorter than half *bin_size* is dropped.
    label_map : dict[str, int] or None
        ``{condition_name: class_label}``.  Defaults to
        ``{'baseline': 0, 'post_injury': 1}``.  Conditions not listed here are
        ignored, so you can keep a full condition_map and still train two-class.
    corr_bin_ms : float
        Sub-bin width (ms) used for the correlation / dimensionality estimate
        inside each bin.  Default 50 ms.
    min_units : int
        Bins are always emitted, but if fewer than this many units are present
        the ``sync`` family is left NaN (too few for a covariance estimate).
    burst_threshold_ms : float
        Passed to the temporal features.  Default 10 ms.

    Returns
    -------
    pd.DataFrame
        One row per bin.  Columns: all of :data:`ALL_FEATURES`, plus
        ``animal_id``, ``condition``, ``label``, ``bin_center_sec``,
        ``n_units``.  Bins whose features are entirely NaN are dropped.
    """
    if label_map is None:
        label_map = {'baseline': 0, 'post_injury': 1}

    srate = gate_boundaries[0]['sRate']
    sub_bin_samples = corr_bin_ms / 1000.0 * srate

    # Fixed unit order, sorted spike arrays (samples, from g0).
    spike_arrays = []
    for shank_id in sorted(shanks_data.keys()):
        for cluster_id in sorted(shanks_data[shank_id].keys()):
            spike_arrays.append(
                np.sort(shanks_data[shank_id][cluster_id]['spike_times']))
    n_units_total = len(spike_arrays)

    rows = []
    for condition, label in label_map.items():
        if condition not in condition_map:
            print(f"[featurize:{animal_id}] condition '{condition}' not in "
                  f"condition_map — skipped.")
            continue

        for win_start, win_end in condition_map[condition]:
            edges = np.arange(win_start, win_end, bin_size)
            for b_start in edges:
                b_end = min(b_start + bin_size, win_end)
                duration = b_end - b_start
                if duration < bin_size * 0.5:      # drop short trailing bin
                    continue

                b0 = int(b_start * srate)
                b1 = int(b_end * srate)

                # Per-unit spikes in this bin (slice of each sorted array).
                in_bin = []
                counts_full = np.empty(n_units_total)
                for i, spk in enumerate(spike_arrays):
                    lo = np.searchsorted(spk, b0, side='left')
                    hi = np.searchsorted(spk, b1, side='left')
                    seg = spk[lo:hi]
                    in_bin.append(seg)
                    counts_full[i] = hi - lo

                rates = counts_full / duration            # Hz per unit

                feat = {}
                feat.update(_rate_features(rates))
                feat.update(_temporal_features(in_bin, srate, burst_threshold_ms))
                feat.update(_aggregate_features(rates))

                if n_units_total >= min_units:
                    n_sub = max(int(duration * 1000.0 / corr_bin_ms), 1)
                    sub_edges = b0 + np.arange(n_sub + 1) * sub_bin_samples
                    sub_counts = np.empty((n_units_total, n_sub))
                    for i, seg in enumerate(in_bin):
                        sub_counts[i], _ = np.histogram(seg, bins=sub_edges)
                    feat.update(_sync_features(sub_counts))
                else:
                    feat.update({k: np.nan for k in FEATURE_FAMILIES['sync']})

                feat.update({
                    'animal_id':      animal_id,
                    'condition':      condition,
                    'label':          int(label),
                    'bin_center_sec': (b_start + b_end) / 2.0,
                    'n_units':        n_units_total,
                })
                rows.append(feat)

    df = pd.DataFrame(rows)
    if df.empty:
        print(f"[featurize:{animal_id}] produced no bins.")
        return df

    # Drop bins with no usable features at all.
    all_nan = df[ALL_FEATURES].isna().all(axis=1)
    if all_nan.any():
        df = df[~all_nan].reset_index(drop=True)

    n_pre = int((df['label'] == 0).sum())
    n_post = int((df['label'] == 1).sum())
    print(f"[featurize:{animal_id}] {len(df)} bins  "
          f"(label0={n_pre}, label1={n_post})  from {n_units_total} units.")
    return df


# ===========================================================================
# 2. DATASET ASSEMBLY
# ===========================================================================

def build_dataset(animal_features, feature_cols=None, dropna=True):
    """Stack per-animal feature tables into a single design matrix.

    Parameters
    ----------
    animal_features : dict[str, pd.DataFrame] or list[pd.DataFrame]
        The :func:`featurize_animal` output for each animal.  If a dict, the
        keys are ignored in favour of each frame's own ``animal_id`` column
        (so the grouping is never ambiguous).
    feature_cols : list[str] or None
        Which feature columns to keep.  ``None`` (default) keeps every feature
        in :data:`ALL_FEATURES`.  Pass :func:`feature_columns` output for an
        ablation.
    dropna : bool
        Drop rows with any NaN in the selected feature columns (default True).
        Classifiers cannot consume NaN, so this is normally what you want; the
        count dropped is reported.

    Returns
    -------
    X : pd.DataFrame, shape (n_bins_total, n_features)
        The design matrix (feature columns only).
    y : ndarray, shape (n_bins_total,)
        Class labels (0 = baseline, 1 = post-injury).
    groups : ndarray, shape (n_bins_total,)
        ``animal_id`` per row — the grouping variable for LOAO.
    feature_cols : list[str]
        The columns actually used (echoed for convenience).
    meta : pd.DataFrame
        The non-feature columns (``animal_id``, ``condition``, ``label``,
        ``bin_center_sec``, ``n_units``) aligned row-for-row with *X*.
    """
    if isinstance(animal_features, dict):
        frames = list(animal_features.values())
    else:
        frames = list(animal_features)
    frames = [f for f in frames if f is not None and not f.empty]
    if not frames:
        raise ValueError("No non-empty animal feature tables supplied.")

    full = pd.concat(frames, ignore_index=True)

    if feature_cols is None:
        feature_cols = list(ALL_FEATURES)

    if dropna:
        n_before = len(full)
        full = full.dropna(subset=feature_cols).reset_index(drop=True)
        if n_before > len(full):
            print(f"[build_dataset] dropped {n_before - len(full)} bins with "
                  f"NaN in selected features ({len(full)} retained).")

    meta_cols = ['animal_id', 'condition', 'label', 'bin_center_sec', 'n_units']
    X = full[feature_cols].copy()
    y = full['label'].to_numpy()
    groups = full['animal_id'].to_numpy()
    meta = full[meta_cols].copy()

    # Report class balance per animal — this drives the permutation null level.
    print("[build_dataset] bins per animal (label0 / label1):")
    for aid in pd.unique(groups):
        sub = meta[meta['animal_id'] == aid]
        print(f"    {aid:20s}  {int((sub['label']==0).sum()):4d} / "
              f"{int((sub['label']==1).sum()):4d}")
    return X, y, groups, feature_cols, meta


# ===========================================================================
# 3. MODELS
# ===========================================================================
#
# Every model is a Pipeline whose first step is a per-fold StandardScaler.
# Fitting the scaler *inside* the pipeline guarantees it is re-fit on the
# training animals only during cross-validation, so the held-out animal's
# distribution never leaks into preprocessing.  QDA and Gaussian-NB additionally
# reduce to a few PCA dimensions first, because a full per-class covariance in
# ~20 raw dimensions would wildly overfit ~8 animals.

def default_models(n_pca=4):
    """Construct the standard bake-off of linear / quadratic classifiers.

    Parameters
    ----------
    n_pca : int
        Number of PCA components QDA and Gaussian-NB are reduced to before
        fitting per-class covariances.  Default 4.

    Returns
    -------
    dict[str, sklearn.pipeline.Pipeline]
        ``logreg_l2``
            L2-regularised logistic regression — the robust workhorse; its
            coefficient vector is the interpretable "injury axis".
        ``logreg_l1``
            L1-regularised logistic regression — a *sparse* axis, i.e. a claim
            of the form "injury = these few population variables".
        ``lda``
            Linear discriminant analysis with Ledoit–Wolf shrinkage.  For two
            classes its single discriminant dimension *is* the injury axis;
            agreement with logreg is a robustness check.
        ``qda``
            Quadratic discriminant analysis on ``n_pca`` PCs — tests whether the
            population state also changes *shape/spread* post-injury, not just
            its mean.  Only trustworthy after the PCA reduction.
        ``gnb``
            Gaussian naive Bayes on ``n_pca`` PCs — the maximally-regularised
            (diagonal-covariance) cousin of QDA.
    """
    def pipe(*steps):
        return Pipeline(list(steps))

    scaler = ('scaler', StandardScaler())
    pca = ('pca', PCA(n_components=n_pca))
    return {
        'logreg_l2': pipe(scaler,
                          ('clf', LogisticRegression(
                              penalty='l2', C=1.0, max_iter=2000,
                              class_weight='balanced'))),
        'logreg_l1': pipe(scaler,
                          ('clf', LogisticRegression(
                              penalty='l1', C=1.0, solver='liblinear',
                              max_iter=2000, class_weight='balanced'))),
        'lda': pipe(scaler,
                    ('clf', LinearDiscriminantAnalysis(
                        solver='lsqr', shrinkage='auto'))),
        'qda': pipe(scaler, pca,
                    ('clf', QuadraticDiscriminantAnalysis())),
        'gnb': pipe(scaler, pca, ('clf', GaussianNB())),
    }


# ===========================================================================
# 4. LEAVE-ONE-ANIMAL-OUT EVALUATION
# ===========================================================================

def _linear_axis(fitted_pipeline, feature_cols):
    """Extract a standardized-space weight vector from a fitted linear pipeline.

    Returns ``None`` for models that expose no single linear direction (QDA,
    GNB).  The vector lives in the StandardScaler'd feature space, so it is
    directly comparable across folds and its entries rank feature importance.
    """
    clf = fitted_pipeline.named_steps.get('clf')
    coef = getattr(clf, 'coef_', None)
    if coef is None or 'pca' in fitted_pipeline.named_steps:
        return None
    return pd.Series(np.ravel(coef), index=feature_cols)


def run_loao(X, y, groups, feature_cols, models=None):
    """Leave-one-animal-out evaluation of every model.

    For each held-out animal the models are trained on all *other* animals and
    used to predict every bin of the held-out one.  Per-animal ROC-AUC and
    accuracy are the honest generalisation scores; the pooled AUC aggregates all
    held-out predictions.  For linear models the fold weight vectors are averaged
    into a single **mean injury axis**.

    Parameters
    ----------
    X : pd.DataFrame
        Design matrix from :func:`build_dataset`.
    y, groups : ndarray
        Labels and per-row animal id from :func:`build_dataset`.
    feature_cols : list[str]
        Feature column names (for labelling the mean axis).
    models : dict[str, Pipeline] or None
        Defaults to :func:`default_models`.

    Returns
    -------
    dict
        ``per_animal`` : pd.DataFrame
            One row per (model, held-out animal): ``auc``, ``accuracy``,
            ``n_bins``, ``n_pos``, ``n_neg``.  AUC is NaN for an animal that
            has only one class of bins.
        ``summary`` : pd.DataFrame
            Per model: mean/median held-out AUC across animals, pooled AUC, and
            mean accuracy.
        ``mean_axis`` : dict[str, pd.Series]
            Mean standardized weight vector per linear model (feature-indexed).
        ``predictions`` : pd.DataFrame
            Every held-out prediction: ``model``, ``animal_id``, ``y_true``,
            ``y_prob``, ``y_pred`` — feed this to :func:`project_onto_axis`
            plots or your own diagnostics.
    """
    if models is None:
        models = default_models()

    logo = LeaveOneGroupOut()
    per_animal, predictions = [], []
    axis_accum = {name: [] for name in models}

    for name, model in models.items():
        for train_idx, test_idx in logo.split(X, y, groups):
            aid = groups[test_idx][0]
            Xtr, Xte = X.iloc[train_idx], X.iloc[test_idx]
            ytr, yte = y[train_idx], y[test_idx]

            model.fit(Xtr, ytr)

            # Probability of the positive (post-injury) class.
            if hasattr(model, 'predict_proba'):
                prob = model.predict_proba(Xte)[:, 1]
            else:                                  # LDA lsqr always has it; guard
                prob = model.decision_function(Xte)
            pred = model.predict(Xte)

            auc = (roc_auc_score(yte, prob)
                   if len(np.unique(yte)) == 2 else np.nan)
            per_animal.append({
                'model': name, 'animal_id': aid,
                'auc': auc, 'accuracy': accuracy_score(yte, pred),
                'n_bins': len(yte),
                'n_pos': int((yte == 1).sum()), 'n_neg': int((yte == 0).sum()),
            })
            for t, p, q in zip(yte, pred, prob):
                predictions.append({'model': name, 'animal_id': aid,
                                    'y_true': int(t), 'y_pred': int(p),
                                    'y_prob': float(q)})

            ax = _linear_axis(model, feature_cols)
            if ax is not None:
                axis_accum[name].append(ax)

    per_animal = pd.DataFrame(per_animal)
    predictions = pd.DataFrame(predictions)

    # Pooled AUC uses all held-out predictions at once.
    summary_rows = []
    for name in models:
        pa = per_animal[per_animal['model'] == name]
        pr = predictions[predictions['model'] == name]
        pooled = (roc_auc_score(pr['y_true'], pr['y_prob'])
                  if pr['y_true'].nunique() == 2 else np.nan)
        summary_rows.append({
            'model':          name,
            'mean_auc':       pa['auc'].mean(),
            'median_auc':     pa['auc'].median(),
            'pooled_auc':     pooled,
            'mean_accuracy':  pa['accuracy'].mean(),
            'n_animals':      pa['animal_id'].nunique(),
        })
    summary = pd.DataFrame(summary_rows).sort_values(
        'mean_auc', ascending=False).reset_index(drop=True)

    mean_axis = {name: (pd.concat(v, axis=1).mean(axis=1)
                        if v else None)
                 for name, v in axis_accum.items()}
    mean_axis = {k: v for k, v in mean_axis.items() if v is not None}

    return {'per_animal': per_animal, 'summary': summary,
            'mean_axis': mean_axis, 'predictions': predictions}


def summarise_loao(results):
    """Pretty-print a :func:`run_loao` result: ranking table + top axis features."""
    sep = '-' * 66
    print(sep)
    print("  Leave-one-animal-out summary (ranked by mean held-out AUC)")
    print(sep)
    s = results['summary']
    print(f"  {'model':12s} {'mean_auc':>9s} {'median':>8s} "
          f"{'pooled':>8s} {'mean_acc':>9s}")
    for _, r in s.iterrows():
        print(f"  {r['model']:12s} {r['mean_auc']:9.3f} {r['median_auc']:8.3f} "
              f"{r['pooled_auc']:8.3f} {r['mean_accuracy']:9.3f}")
    print(sep)

    best = s.iloc[0]['model']
    if best in results['mean_axis']:
        axis = results['mean_axis'][best].sort_values(
            key=lambda v: v.abs(), ascending=False)
        print(f"  Injury axis for '{best}' - top features "
              f"(standardized weight):")
        for feat, w in axis.head(8).items():
            arrow = 'higher post-injury' if w > 0 else 'lower post-injury'
            print(f"    {feat:22s} {w:+.3f}   {arrow}")
        print(sep)


# ===========================================================================
# 5. CONFOUND CONTROLS
# ===========================================================================

def permutation_null(X, y, groups, feature_cols, model=None,
                     n_permutations=200, metric='mean_auc', random_state=0):
    """Chance level for LOAO, given the exact per-animal class structure.

    The labels are shuffled **within each animal** (preserving each animal's
    baseline/post-injury *counts*) and the full LOAO is rerun.  Repeating this
    builds the null distribution of the score you would see with no real
    injury signal, which — because bins are unbalanced and correlated — is
    generally *not* 0.5.  The one-sided p-value is the fraction of the null at
    or above the observed score.

    Parameters
    ----------
    X, y, groups, feature_cols
        As returned by :func:`build_dataset`.
    model : sklearn Pipeline or None
        A *single* model to test (defaults to the L2 logistic regression).  The
        null is model-specific, so pass the same model you are reporting.
    n_permutations : int
        Number of shuffles.  200 gives a p-value resolution of ~0.005.
    metric : {'mean_auc', 'pooled_auc', 'mean_accuracy'}
        Which summary statistic to build the null for.
    random_state : int
        Seed for reproducibility.

    Returns
    -------
    dict
        ``observed`` : float
        ``null`` : ndarray, shape (n_permutations,)
        ``p_value`` : float — ``(1 + #{null >= observed}) / (1 + n)``.
        ``metric`` : str
    """
    if model is None:
        model = {'logreg_l2': default_models()['logreg_l2']}
    elif not isinstance(model, dict):
        model = {'model': model}
    name = next(iter(model))

    observed = run_loao(X, y, groups, feature_cols, models=model
                        )['summary'].iloc[0][metric]

    rng = np.random.default_rng(random_state)
    null = np.empty(n_permutations)
    for i in range(n_permutations):
        y_perm = y.copy()
        for aid in np.unique(groups):
            m = groups == aid
            y_perm[m] = rng.permutation(y_perm[m])
        null[i] = run_loao(X, y_perm, groups, feature_cols,
                           models=model)['summary'].iloc[0][metric]

    p = (1 + int(np.sum(null >= observed))) / (1 + n_permutations)
    print(f"[permutation_null] {name} {metric}: observed={observed:.3f}, "
          f"null mean={null.mean():.3f}, p={p:.4f} ({n_permutations} perms)")
    return {'observed': float(observed), 'null': null,
            'p_value': float(p), 'metric': metric}


def drift_control(animal_features, feature_cols=None, model=None,
                  baseline_condition='baseline'):
    """The drift floor: can we separate *early* from *late* baseline bins?

    Because baseline always precedes injury in time, any monotonic drift
    (electrode settling, anaesthesia) will make baseline itself look
    time-varying.  This relabels each animal's baseline bins as early (first
    half) vs late (second half) and runs the identical LOAO.  A **high** AUC
    here means time alone is separable — your injury AUC must clear this floor
    to be interpreted as injury rather than drift.

    Parameters
    ----------
    animal_features : dict[str, pd.DataFrame] or list[pd.DataFrame]
        The same per-animal tables passed to :func:`build_dataset`.
    feature_cols : list[str] or None
        Feature subset (default all).
    model : sklearn Pipeline or None
        Defaults to the L2 logistic regression.
    baseline_condition : str
        Name of the baseline condition in the tables.  Default ``'baseline'``.

    Returns
    -------
    dict
        The :func:`run_loao` result for the early-vs-late baseline problem, plus
        ``floor_auc`` (the mean held-out AUC you must beat).
    """
    if isinstance(animal_features, dict):
        frames = list(animal_features.values())
    else:
        frames = list(animal_features)

    relabelled = []
    for f in frames:
        if f is None or f.empty:
            continue
        base = f[f['condition'] == baseline_condition].copy()
        if base.empty:
            continue
        # Early half → 0, late half → 1, split at the median bin-centre time.
        cut = base['bin_center_sec'].median()
        base['label'] = (base['bin_center_sec'] > cut).astype(int)
        base['condition'] = np.where(base['label'] == 0,
                                     'baseline_early', 'baseline_late')
        relabelled.append(base)

    if not relabelled:
        raise ValueError(f"No '{baseline_condition}' bins found for drift control.")

    X, y, groups, cols, _ = build_dataset(relabelled, feature_cols=feature_cols)
    models = ({'logreg_l2': default_models()['logreg_l2']}
              if model is None else {'drift_model': model})
    res = run_loao(X, y, groups, cols, models=models)
    res['floor_auc'] = float(res['summary'].iloc[0]['mean_auc'])
    print(f"[drift_control] baseline early-vs-late floor AUC = "
          f"{res['floor_auc']:.3f}  (injury AUC must exceed this)")
    return res


# ===========================================================================
# 6. INTERPRETATION
# ===========================================================================

def project_onto_axis(X, meta, axis):
    """Project every bin onto an injury axis for plotting all animals together.

    Standardizes each feature globally (for display only — this is *not* the CV
    pipeline) and takes the dot product with *axis*.  Overlaying the resulting
    per-animal trajectories shows whether injury moves every animal the same way
    along one shared direction.

    Parameters
    ----------
    X : pd.DataFrame
        Design matrix from :func:`build_dataset`.
    meta : pd.DataFrame
        The aligned metadata from :func:`build_dataset`.
    axis : pd.Series
        A weight vector from ``results['mean_axis'][model]``.

    Returns
    -------
    pd.DataFrame
        *meta* plus a ``projection`` column (position along the axis).
    """
    cols = list(axis.index)
    Z = (X[cols] - X[cols].mean()) / X[cols].std(ddof=0).replace(0, 1.0)
    proj = Z.to_numpy() @ axis.to_numpy()
    out = meta.copy()
    out['projection'] = proj
    return out


def plot_loao(results, drift=None, null=None, ax=None):
    """Bar plot of per-animal held-out AUC for the best model, with controls.

    Draws one bar per held-out animal (best model by mean AUC), a line at the
    drift floor if *drift* is given, and a shaded permutation-null band if
    *null* is given.  Requires matplotlib; imported lazily so the module has no
    hard plotting dependency.

    Parameters
    ----------
    results : dict
        A :func:`run_loao` result.
    drift : dict or None
        A :func:`drift_control` result; its ``floor_auc`` is drawn as a line.
    null : dict or None
        A :func:`permutation_null` result; its 95th percentile is shaded.
    ax : matplotlib Axes or None

    Returns
    -------
    matplotlib.axes.Axes
    """
    import matplotlib.pyplot as plt

    best = results['summary'].iloc[0]['model']
    pa = results['per_animal']
    pa = pa[pa['model'] == best].sort_values('auc')

    if ax is None:
        _, ax = plt.subplots(figsize=(7, 4))
    ax.bar(pa['animal_id'], pa['auc'], color='#4477aa')
    ax.axhline(0.5, ls=':', c='k', lw=1, label='chance (0.5)')

    if null is not None:
        hi = np.percentile(null['null'], 95)
        ax.axhspan(null['null'].min(), hi, color='grey', alpha=0.15,
                   label='perm. null (≤95th)')
    if drift is not None:
        ax.axhline(drift['floor_auc'], ls='--', c='#cc6677', lw=1.5,
                   label=f"drift floor ({drift['floor_auc']:.2f})")

    ax.set_ylabel('held-out AUC')
    ax.set_title(f"LOAO — {best}  (mean AUC "
                 f"{results['summary'].iloc[0]['mean_auc']:.3f})")
    ax.set_ylim(0, 1)
    ax.tick_params(axis='x', rotation=45)
    ax.legend(fontsize=8, loc='lower right')
    return ax
