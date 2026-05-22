import numpy as np
import pandas as pd


def compute_firing_rates(split, condition_map):
    """Compute per-unit firing rate for each condition.

    The firing rate denominator is the **sum of active recording durations**
    across all windows in a condition. For combined conditions this excludes
    the zero-padded gap between gates, preventing underestimation of firing
    rate in those conditions.

    Parameters
    ----------
    split : dict
        ``{condition_name: shanks_data}`` — output of
        :func:`~spine_np.conditions.filter_spikes_by_condition`.
    condition_map : dict
        ``{condition_name: [(start_sec, end_sec), ...]}`` — output of
        :func:`~spine_np.conditions.build_condition_map`. Used to derive
        the correct active duration per condition.

    Returns
    -------
    pd.DataFrame
        Columns: ``cluster_id``, ``shank``, ``condition``,
        ``firing_rate_hz``, ``n_spikes``, ``active_duration_sec``.
    """
    records = []

    for condition, shanks_data in split.items():
        # Sum of window durations — gaps are NOT counted
        active_duration = sum(
            end - start for start, end in condition_map[condition]
        )

        for shank_id, units in shanks_data.items():
            for cluster_id, unit_data in units.items():
                n_spikes = unit_data['n_spikes']
                records.append({
                    'cluster_id':          cluster_id,
                    'shank':               shank_id,
                    'depth':               unit_data.get('depth', np.nan),
                    'condition':           condition,
                    'firing_rate_hz':      n_spikes / active_duration,
                    'n_spikes':            n_spikes,
                    'active_duration_sec': active_duration,
                })

    df = pd.DataFrame(records)

    # Summary
    print("Firing rate summary (mean ± std across units):")
    for cond in df['condition'].unique():
        sub = df[df['condition'] == cond]['firing_rate_hz']
        print(f"  {cond:20s}  {sub.mean():.2f} ± {sub.std():.2f} Hz  "
              f"(n={len(sub)} units)")

    return df


# ---------------------------------------------------------------------------
# Internal constant — epsilon used only for log/division stability
# ---------------------------------------------------------------------------
_EPS = 1e-6


def classify_unit_responses(
    fr_df,
    baseline_condition='baseline',
    injury_condition='post_injury',
    drug_condition='post_drug',
    min_baseline_rate=0.1,
    fold_threshold=1.5,
    newly_active_threshold=0.5,
):
    """Classify each unit's response to injury and drug treatment.

    Each unit receives two labels — an **injury response** (post_injury vs.
    baseline) and a **drug response** (post_drug vs. baseline, with direction
    relative to post_injury used to distinguish partial recovery from no
    effect).

    Injury response categories
    --------------------------
    ``increased``
        post_injury / baseline > *fold_threshold*.
    ``decreased``
        post_injury / baseline < 1 / *fold_threshold*.
    ``unchanged``
        post_injury within *fold_threshold* of baseline.
    ``newly_active``
        baseline < *min_baseline_rate* AND post_injury ≥ *newly_active_threshold*.
    ``silent_both``
        baseline < *min_baseline_rate* AND post_injury < *newly_active_threshold*.

    Drug response categories (for classifiable units only)
    ------------------------------------------------------
    ``recovered``
        post_drug is within *fold_threshold* of baseline — returned to
        the pre-injury zone.
    ``partial``
        post_drug did not recover fully, but moved toward baseline compared
        to post_injury (distance in log-fold space decreased).
    ``unchanged``
        post_drug within *fold_threshold* of post_injury — drug had no
        population-level effect on this unit.
    ``further_changed``
        post_drug moved away from baseline compared to post_injury.
    ``not_classifiable``
        Assigned to ``newly_active`` / ``silent_both`` units whose baseline
        is below *min_baseline_rate*.

    Parameters
    ----------
    fr_df : pd.DataFrame
        Output of :func:`compute_firing_rates`.
    baseline_condition : str
        Name of the baseline condition. Default ``'baseline'``.
    injury_condition : str
        Name of the injury condition. Default ``'post_injury'``.
    drug_condition : str
        Name of the drug condition. Default ``'post_drug'``.
    min_baseline_rate : float
        Units with baseline firing rate below this are classified as
        ``newly_active`` or ``silent_both`` and excluded from fold-change
        comparisons. Default ``0.1`` Hz.
    fold_threshold : float
        Multiplicative threshold for all response categories. Default ``1.5``.
    newly_active_threshold : float
        Minimum post-injury firing rate for a near-zero-baseline unit to be
        called ``newly_active``. Default ``0.5`` Hz.

    Returns
    -------
    pd.DataFrame
        One row per unit. Columns: ``cluster_id``, ``shank``, ``depth``,
        ``baseline_fr``, ``injury_fr``, ``drug_fr``, ``injury_fold``,
        ``drug_fold_vs_baseline``, ``drug_fold_vs_injury``,
        ``injury_response``, ``drug_response``.
    """
    # --- Pivot to unit × condition ---
    pivot = fr_df.pivot_table(
        index='cluster_id', columns='condition',
        values='firing_rate_hz', aggfunc='mean',
    )

    meta = (
        fr_df[['cluster_id', 'shank', 'depth']]
        .drop_duplicates('cluster_id')
        .set_index('cluster_id')
    )

    records = []

    for cluster_id, row in pivot.iterrows():
        bl  = row.get(baseline_condition, np.nan)
        inj = row.get(injury_condition,   np.nan)
        drg = row.get(drug_condition,     np.nan)

        shank = meta.at[cluster_id, 'shank'] if cluster_id in meta.index else np.nan
        depth = meta.at[cluster_id, 'depth'] if cluster_id in meta.index else np.nan

        # ── Near-zero baseline: cannot fold-change classify ──────────────
        if np.isnan(bl) or bl < min_baseline_rate:
            inj_resp = (
                'newly_active'
                if (not np.isnan(inj) and inj >= newly_active_threshold)
                else 'silent_both'
            )
            records.append({
                'cluster_id':           cluster_id,
                'shank':                shank,
                'depth':                depth,
                'baseline_fr':          bl,
                'injury_fr':            inj,
                'drug_fr':              drg,
                'injury_fold':          np.nan,
                'drug_fold_vs_baseline': np.nan,
                'drug_fold_vs_injury':  (drg / inj
                                         if (not np.isnan(drg) and
                                             not np.isnan(inj) and inj > 0)
                                         else np.nan),
                'injury_response':      inj_resp,
                'drug_response':        'not_classifiable',
            })
            continue

        # ── Injury response ───────────────────────────────────────────────
        if np.isnan(inj):
            inj_resp      = 'no_data'
            injury_fold   = np.nan
        else:
            injury_fold = inj / bl          # 0 is a valid value (silenced)
            if injury_fold > fold_threshold:
                inj_resp = 'increased'
            elif injury_fold < 1.0 / fold_threshold:
                inj_resp = 'decreased'
            else:
                inj_resp = 'unchanged'

        # ── Drug response ─────────────────────────────────────────────────
        if np.isnan(drg) or np.isnan(inj):
            drg_resp              = 'no_data'
            drug_fold_vs_baseline = np.nan
            drug_fold_vs_injury   = np.nan
        else:
            drug_fold_vs_baseline = drg / bl
            drug_fold_vs_injury   = drg / inj if inj > 0 else np.nan

            # EPS-stabilised versions used only inside classification logic
            drg_c = max(drg, _EPS)
            inj_c = max(inj, _EPS)

            drug_fold_c         = drg_c / bl
            drug_fold_inj_c     = drg_c / inj_c
            dist_injury_from_bl = abs(np.log(inj_c / bl))
            dist_drug_from_bl   = abs(np.log(drug_fold_c))

            # Step 1 — Recovered?
            if (1.0 / fold_threshold) <= drug_fold_c <= fold_threshold:
                drg_resp = 'recovered'

            # Step 2 — Drug unchanged relative to injury state?
            elif (1.0 / fold_threshold) <= drug_fold_inj_c <= fold_threshold:
                drg_resp = 'unchanged'

            # Step 3 — Direction: partial recovery or further changed?
            elif dist_drug_from_bl < dist_injury_from_bl:
                drg_resp = 'partial'
            else:
                drg_resp = 'further_changed'

        records.append({
            'cluster_id':            cluster_id,
            'shank':                 shank,
            'depth':                 depth,
            'baseline_fr':           bl,
            'injury_fr':             inj,
            'drug_fr':               drg,
            'injury_fold':           injury_fold,
            'drug_fold_vs_baseline': drug_fold_vs_baseline,
            'drug_fold_vs_injury':   drug_fold_vs_injury,
            'injury_response':       inj_resp,
            'drug_response':         drg_resp,
        })

    df = pd.DataFrame(records)

    # ── Summary ───────────────────────────────────────────────────────────
    n_total = len(df)
    classifiable = df[~df['injury_response'].isin(
        ['newly_active', 'silent_both', 'no_data']
    )]
    n_class = len(classifiable)

    _sep = "-" * 54
    print(_sep)
    print("  Unit Response Classification Summary")
    print(_sep)
    print(f"  Total units              : {n_total}")
    print(f"  min_baseline_rate        : {min_baseline_rate}")
    print(f"  fold_threshold           : {fold_threshold}")
    print(f"  newly_active_threshold   : {newly_active_threshold}")
    print(_sep)
    print("  Injury response")

    inj_order = ['increased', 'decreased', 'unchanged',
                 'newly_active', 'silent_both']
    for cat in inj_order:
        n   = int((df['injury_response'] == cat).sum())
        pct = 100 * n / n_total
        print(f"    {cat:20s}  {n:4d}  ({pct:5.1f}%)")

    print(_sep)
    print(f"  Drug response  (n={n_class} classifiable units)")

    drg_order = ['recovered', 'partial', 'unchanged', 'further_changed']
    for cat in drg_order:
        n   = int((classifiable['drug_response'] == cat).sum())
        pct = 100 * n / n_class if n_class else 0
        print(f"    {cat:20s}  {n:4d}  ({pct:5.1f}%)")

    print(_sep)
    print("  Cross-tabulation  (injury x drug)")
    cross = pd.crosstab(
        classifiable['injury_response'],
        classifiable['drug_response'],
        dropna=False,
    ).reindex(
        index=[c for c in ['decreased', 'unchanged', 'increased']
               if c in classifiable['injury_response'].values],
        columns=[c for c in drg_order
                 if c in classifiable['drug_response'].values],
        fill_value=0,
    )
    print(cross.to_string(
        index=True,
        line_width=54,
    ))
    print(_sep)

    return df


# ---------------------------------------------------------------------------
# Population PCA
# ---------------------------------------------------------------------------

def compute_population_pca(
    fr_df,
    condition_order=None,
    log_transform=True,
    scale=True,
    min_firing_rate=0.0,
    n_components=None,
):
    """Run PCA on the population firing rate matrix.

    Constructs a ``(n_units × n_conditions)`` matrix of mean firing rates,
    then decomposes it via SVD.  Two complementary views of the decomposition
    are returned:

    * **Condition scores** — where each condition sits in PC space; plotting
      these as a trajectory shows how much injury displaces the population
      state and whether the drug restores it.
    * **Unit scores** — where each unit sits in PC space; colouring these by
      response category shows whether the classification maps onto geometric
      structure in the data.

    .. note::
        With 3 conditions and per-unit mean-centering the matrix is at most
        rank 2, so exactly **two** non-trivial PCs are returned.  This maps
        naturally to a 2-D scatter for both output views.

    Parameters
    ----------
    fr_df : pd.DataFrame
        Output of :func:`compute_firing_rates`.
    condition_order : list[str] or None
        Ordered list of condition names to include.  Conditions absent from
        *fr_df* are skipped with a warning.  If None, all conditions found in
        *fr_df* are used (alphabetical order).
    log_transform : bool
        Apply ``log(FR + 0.001)`` before any centering/scaling.  Strongly
        recommended when firing rates span orders of magnitude.  Default True.
    scale : bool
        Z-score each unit's values across conditions after centering.  Gives
        equal weight to all units regardless of absolute firing rate.
        Default True.
    min_firing_rate : float
        Drop units whose maximum firing rate across all conditions is below
        this value.  Applied *before* log-transform.  Default ``0.0`` (keep
        all).
    n_components : int or None
        Number of principal components to retain.  Defaults to
        ``min(n_units, n_conditions)``.

    Returns
    -------
    dict with keys:

    ``unit_scores`` : pd.DataFrame, shape (n_units, n_components)
        Each unit's coordinates in PC space (index = cluster_id).
    ``condition_scores`` : pd.DataFrame, shape (n_conditions, n_components)
        Each condition's coordinates in PC space (index = condition name).
        Use these to plot the population trajectory.
    ``unit_loadings`` : pd.DataFrame, shape (n_units, n_components)
        Left singular vectors — unit weights on each PC (index = cluster_id).
    ``condition_loadings`` : pd.DataFrame, shape (n_conditions, n_components)
        Right singular vectors — condition weights on each PC.
    ``explained_variance_ratio`` : ndarray, shape (n_components,)
        Fraction of total variance explained by each PC.
    ``singular_values`` : ndarray
    ``condition_order`` : list[str]
    ``cluster_ids`` : ndarray
    ``n_units`` : int
    ``log_transform`` : bool
    ``scale`` : bool
    ``matrix_centered`` : pd.DataFrame
        The centred (and optionally log-transformed + scaled) input matrix
        used for the SVD.
    """
    # ── Pivot to units × conditions ───────────────────────────────────────
    pivot = fr_df.pivot_table(
        index='cluster_id', columns='condition',
        values='firing_rate_hz', aggfunc='mean',
    )

    if condition_order is None:
        condition_order = sorted(pivot.columns.tolist())

    available = [c for c in condition_order if c in pivot.columns]
    missing   = [c for c in condition_order if c not in pivot.columns]
    if missing:
        print(f"[PCA] Warning: conditions not found in data and skipped: {missing}")
    condition_order = available

    pivot = pivot[condition_order]

    # Drop units missing any condition
    n_before = len(pivot)
    pivot    = pivot.dropna()
    if n_before > len(pivot):
        print(f"[PCA] Dropped {n_before - len(pivot)} units with missing "
              f"firing rates ({len(pivot)} units retained).")

    # Minimum rate filter (on raw rates, before log)
    if min_firing_rate > 0.0:
        pivot = pivot[pivot.max(axis=1) >= min_firing_rate]
        print(f"[PCA] After min_firing_rate={min_firing_rate} Hz filter: "
              f"{len(pivot)} units.")

    if len(pivot) < 2:
        raise ValueError(
            f"Only {len(pivot)} unit(s) remain after filtering — "
            "cannot run PCA.  Relax min_firing_rate or check condition names."
        )

    X = pivot.values.astype(float)   # (n_units, n_conditions)
    n_units, n_conds = X.shape

    # ── Optional log-transform ────────────────────────────────────────────
    if log_transform:
        X = np.log(X + 1e-3)         # 1 mHz floor — well below noise

    # ── Centre each unit across conditions ────────────────────────────────
    X_c = X - X.mean(axis=1, keepdims=True)

    # ── Optional z-score (scale to unit variance across conditions) ───────
    if scale:
        std = X_c.std(axis=1, keepdims=True)
        # Guard against near-constant units (all conditions ~ same FR)
        std = np.where(std < 1e-10, 1.0, std)
        X_c = X_c / std

    # ── SVD (compact form, k = min(n_units, n_conds)) ─────────────────────
    U, s, Vt = np.linalg.svd(X_c, full_matrices=False)
    # U   : (n_units, k)
    # s   : (k,)
    # Vt  : (k, n_conds)

    k = len(s)
    if n_components is None:
        n_components = k
    n_components = min(n_components, k)

    ev_ratio = (s ** 2) / (s ** 2).sum()
    pc_cols  = [f'PC{i + 1}' for i in range(n_components)]

    # ── Unit scores: coordinates of each unit in PC space ─────────────────
    # U @ diag(s)  →  (n_units, n_components)
    unit_scores = U[:, :n_components] * s[:n_components]

    # ── Condition scores: population trajectory in PC space ───────────────
    # From the relationship X_c.T = Vt.T @ diag(s) @ U.T:
    # Condition scores = Vt[:n_components,:].T @ diag(s[:n_components])
    # shape: (n_conds, n_components)
    condition_scores = Vt[:n_components, :].T * s[:n_components]

    # ── Loadings ──────────────────────────────────────────────────────────
    unit_loadings      = U[:, :n_components]           # (n_units, n_components)
    condition_loadings = Vt[:n_components, :].T        # (n_conds, n_components)

    # ── Summary ───────────────────────────────────────────────────────────
    _sep = "-" * 54
    print(_sep)
    print("  PCA Summary")
    print(_sep)
    print(f"  Units            : {n_units}")
    print(f"  Conditions       : {n_conds}")
    print(f"  Log-transformed  : {log_transform}")
    print(f"  Z-scored         : {scale}")
    print(_sep)
    cum = 0.0
    for i in range(n_components):
        cum += ev_ratio[i]
        print(f"  PC{i+1}: {100*ev_ratio[i]:5.1f}%  "
              f"(cumulative {100*cum:5.1f}%)")
    print(_sep)

    return {
        'unit_scores':              pd.DataFrame(
                                        unit_scores,
                                        index=pivot.index, columns=pc_cols),
        'condition_scores':         pd.DataFrame(
                                        condition_scores,
                                        index=condition_order, columns=pc_cols),
        'unit_loadings':            pd.DataFrame(
                                        unit_loadings,
                                        index=pivot.index, columns=pc_cols),
        'condition_loadings':       pd.DataFrame(
                                        condition_loadings,
                                        index=condition_order, columns=pc_cols),
        'explained_variance_ratio': ev_ratio[:n_components],
        'singular_values':          s[:n_components],
        'condition_order':          condition_order,
        'cluster_ids':              pivot.index.values,
        'n_units':                  n_units,
        'log_transform':            log_transform,
        'scale':                    scale,
        'matrix_centered':          pd.DataFrame(
                                        X_c,
                                        index=pivot.index,
                                        columns=condition_order),
    }


# ---------------------------------------------------------------------------
# Population trajectory PCA (Churchland-style time-binned analysis)
# ---------------------------------------------------------------------------

def compute_trajectory_pca(
    shanks_data,
    condition_map,
    gate_boundaries,
    bin_size=10.0,
    condition_order=None,
    log_transform=True,
    scale=True,
    min_firing_rate=0.0,
    n_components=None,
    concatenate=False,
):
    """Run PCA on time-binned firing rates to produce population trajectories.

    Unlike :func:`compute_population_pca` (one point per condition), this
    function slices each condition into short time bins and tracks how the
    population state moves through PC space — a Churchland-style trajectory
    analysis.

    Parameters
    ----------
    shanks_data : dict
        Output of :func:`~spine_np.data_loading.load_spikes` or
        :func:`~spine_np.data_loading.load_spikes_with_amps`.
        Spike times must be in **samples relative to gate 0 start**.
    condition_map : dict
        Output of :func:`~spine_np.conditions.build_condition_map`.
        ``{condition_name: [(start_sec, end_sec), ...]}``
    gate_boundaries : dict
        Output of :func:`~spine_np.conditions.parse_gate_boundaries`.
        ``sRate`` is read from gate 0.
    bin_size : float
        Width of each time bin in seconds. Default ``10.0``.
    condition_order : list[str] or None
        Processing order for conditions. Defaults to insertion order of
        *condition_map*. Conditions absent from *condition_map* are skipped.
    log_transform : bool
        Apply ``log(FR + 1e-3)`` before centering/scaling. Default True.
    scale : bool
        Z-score each unit across all bins after centering. Default True.
    min_firing_rate : float
        Drop units whose peak firing rate (across all bins) is below this
        value. Applied before log-transform. Default ``0.0``.
    n_components : int or None
        PCs to retain. Defaults to ``min(n_units, n_bins)``.
    concatenate : bool
        Controls ``plot_time_sec`` in the returned ``bin_info`` DataFrame.
        If ``False`` (default), ``plot_time_sec`` is the absolute bin centre
        so inter-condition gaps are visible in time-series plots.
        If ``True``, inter-condition gaps are collapsed and
        ``plot_time_sec`` runs continuously across conditions.

    Returns
    -------
    dict with keys:

    ``bin_scores`` : pd.DataFrame, shape (n_bins, n_components)
        Each bin's coordinates in PC space.
    ``bin_info`` : pd.DataFrame
        Columns: ``condition``, ``bin_center_sec``,
        ``time_within_condition_sec``, ``plot_time_sec``.
    ``unit_loadings`` : pd.DataFrame, shape (n_units, n_components)
        Unit weights on each PC (index = cluster_id).
    ``unit_info`` : pd.DataFrame
        ``cluster_id``, ``shank``, ``depth`` in the same row order as
        the PCA matrix.
    ``explained_variance_ratio`` : ndarray
    ``singular_values`` : ndarray
    ``matrix_centered`` : pd.DataFrame, shape (n_units, n_bins)
    ``condition_order`` : list[str]
    ``bin_size`` : float
    ``n_units`` : int
    ``n_bins`` : int
    ``log_transform`` : bool
    ``scale`` : bool
    ``concatenate`` : bool
    """
    sRate = gate_boundaries[0]['sRate']

    # ── Build ordered unit list ───────────────────────────────────────────
    unit_list = []
    for shank_id in sorted(shanks_data.keys()):
        for cluster_id in sorted(shanks_data[shank_id].keys()):
            ud = shanks_data[shank_id][cluster_id]
            unit_list.append({
                'cluster_id':  cluster_id,
                'shank':       shank_id,
                'depth':       ud.get('depth', np.nan),
                'spike_times': ud['spike_times'],   # samples, sorted, from g0
            })

    spike_arrays = [u['spike_times'] for u in unit_list]

    # ── Condition order ───────────────────────────────────────────────────
    if condition_order is None:
        condition_order = list(condition_map.keys())

    available = [c for c in condition_order if c in condition_map]
    missing   = [c for c in condition_order if c not in condition_map]
    if missing:
        print(f"[Trajectory] Conditions not found and skipped: {missing}")
    condition_order = available

    # ── Build bins ────────────────────────────────────────────────────────
    # spike_times are sorted integers — use searchsorted for O(log n) counts
    bin_records = []
    bin_rates   = []
    cumulative_plot_time = 0.0

    for condition in condition_order:
        windows           = condition_map[condition]
        condition_start   = windows[0][0]
        active_duration   = sum(e - s for s, e in windows)

        for win_start, win_end in windows:
            edges = np.arange(win_start, win_end, bin_size)
            for b_start in edges:
                b_end    = min(b_start + bin_size, win_end)
                duration = b_end - b_start

                if duration < bin_size * 0.5:
                    continue

                b_start_s = int(b_start * sRate)
                b_end_s   = int(b_end   * sRate)

                rates = np.array([
                    np.searchsorted(spk, b_end_s,   side='left') -
                    np.searchsorted(spk, b_start_s, side='left')
                    for spk in spike_arrays
                ], dtype=float) / duration

                t_center = (b_start + b_end) / 2.0
                t_within = t_center - condition_start
                plot_t   = (cumulative_plot_time + t_within
                            if concatenate else t_center)

                bin_records.append({
                    'condition':                 condition,
                    'bin_center_sec':            t_center,
                    'time_within_condition_sec': t_within,
                    'plot_time_sec':             plot_t,
                })
                bin_rates.append(rates)

        if concatenate:
            cumulative_plot_time += active_duration

    if not bin_records:
        raise ValueError(
            "No bins created — check condition_map and bin_size."
        )

    bin_info = pd.DataFrame(bin_records).reset_index(drop=True)
    X        = np.array(bin_rates).T     # (n_units, n_bins)
    n_bins   = X.shape[1]
    cluster_ids = [u['cluster_id'] for u in unit_list]

    # ── Minimum rate filter ───────────────────────────────────────────────
    if min_firing_rate > 0.0:
        keep        = X.max(axis=1) >= min_firing_rate
        X           = X[keep]
        unit_list   = [u for u, k in zip(unit_list, keep) if k]
        cluster_ids = [c for c, k in zip(cluster_ids, keep) if k]
        print(f"[Trajectory] After min_firing_rate={min_firing_rate} Hz: "
              f"{X.shape[0]} units retained.")

    if X.shape[0] < 2:
        raise ValueError(
            f"Only {X.shape[0]} unit(s) remain — cannot run PCA. "
            "Relax min_firing_rate or check condition names."
        )

    # ── Log transform ─────────────────────────────────────────────────────
    if log_transform:
        X = np.log(X + 1e-3)

    # ── Centre each unit across all bins ──────────────────────────────────
    X_c = X - X.mean(axis=1, keepdims=True)

    # ── Z-score ───────────────────────────────────────────────────────────
    if scale:
        std = X_c.std(axis=1, keepdims=True)
        std = np.where(std < 1e-10, 1.0, std)
        X_c = X_c / std

    # ── SVD ───────────────────────────────────────────────────────────────
    U, s, Vt = np.linalg.svd(X_c, full_matrices=False)

    k = len(s)
    if n_components is None:
        n_components = k
    n_components = min(n_components, k)

    ev_ratio = (s ** 2) / (s ** 2).sum()
    pc_cols  = [f'PC{i + 1}' for i in range(n_components)]

    # Bin scores: X_c = U @ diag(s) @ Vt  →  Vt.T @ diag(s)  (n_bins, n_components)
    bin_scores    = Vt[:n_components, :].T * s[:n_components]
    unit_loadings = U[:, :n_components]    # (n_units, n_components)

    # ── Summary ───────────────────────────────────────────────────────────
    _sep = '-' * 54
    print(_sep)
    print('  Trajectory PCA Summary')
    print(_sep)
    print(f'  Units            : {X.shape[0]}')
    print(f'  Total bins       : {n_bins}  (bin_size={bin_size} s)')
    print(f'  Log-transformed  : {log_transform}')
    print(f'  Z-scored         : {scale}')
    print(_sep)
    cum = 0.0
    for i in range(n_components):
        cum += ev_ratio[i]
        print(f'  PC{i+1}: {100*ev_ratio[i]:5.1f}%  '
              f'(cumulative {100*cum:5.1f}%)')
    print(_sep)
    for cond in condition_order:
        n_c = int((bin_info['condition'] == cond).sum())
        print(f'  {cond:20s}  {n_c:4d} bins')
    print(_sep)

    unit_info = pd.DataFrame([
        {'cluster_id': u['cluster_id'],
         'shank':      u['shank'],
         'depth':      u['depth']}
        for u in unit_list
    ])

    return {
        'bin_scores':              pd.DataFrame(bin_scores, columns=pc_cols),
        'bin_info':                bin_info,
        'unit_loadings':           pd.DataFrame(
                                       unit_loadings,
                                       index=cluster_ids, columns=pc_cols),
        'unit_info':               unit_info,
        'explained_variance_ratio': ev_ratio[:n_components],
        'singular_values':         s[:n_components],
        'matrix_centered':         pd.DataFrame(
                                       X_c,
                                       index=cluster_ids,
                                       columns=range(n_bins)),
        'condition_order':         condition_order,
        'bin_size':                bin_size,
        'n_units':                 X.shape[0],
        'n_bins':                  n_bins,
        'log_transform':           log_transform,
        'scale':                   scale,
        'concatenate':             concatenate,
    }
