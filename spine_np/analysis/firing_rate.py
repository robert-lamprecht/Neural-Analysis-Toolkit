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
    log_offset=1e-3,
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
        Apply ``log(FR + log_offset)`` before centering/scaling. Default True.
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
    log_offset : float
        Hz added before the log. Default ``1e-3``. With short bins, an offset
        of about one spike per bin (``1 / bin_size``) keeps empty bins of
        slow units from reading as huge swings.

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
        X = np.log(X + log_offset)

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


# ---------------------------------------------------------------------------
# Evoked raster (stimulus-aligned)
# ---------------------------------------------------------------------------

def compute_evoked_rasters(
    shanks_data,
    stim_onsets_samples,
    condition_map,
    pre_ms=50.0,
    post_ms=150.0,
    ap_srate=30000.0,
):
    """Build stimulus-aligned spike rasters for all units, labelled by condition.

    Each stimulus onset is assigned to a condition based on whether it falls
    within that condition's time windows (from *condition_map*).  Onsets that
    do not fall in any condition window are labelled ``'unassigned'``.

    Parameters
    ----------
    shanks_data : dict
        Raw spike data as returned by
        :func:`~spine_np.data_loading.load_spikes_with_amps`.
        Spike times must be in **absolute AP samples** (not re-zeroed).
    stim_onsets_samples : array-like
        Stimulus onset times in absolute AP samples, as returned by
        :func:`~spine_np.data_loading.load_ni_ttl_onsets`.
    condition_map : dict
        ``{condition_name: [(start_sec, end_sec), ...]}`` — output of
        :func:`~spine_np.conditions.build_condition_map`.
    pre_ms : float
        Window before each onset to include (ms).  Default ``50``.
    post_ms : float
        Window after each onset to include (ms).  Default ``150``.
    ap_srate : float
        AP sampling rate (Hz).  Default ``30000``.

    Returns
    -------
    dict
        ``{shank: {cluster_id: {'trials': list[np.ndarray],
                                'trial_conditions': list[str],
                                'depth': float,
                                'shank': int}}}``

        Each entry in ``trials`` is a 1-D array of spike times in **ms**
        relative to the stimulus onset for that trial.
        ``trial_conditions`` is a parallel list of condition labels.
    """
    onsets = np.asarray(stim_onsets_samples, dtype=np.int64)
    pre_s  = int(pre_ms  * ap_srate / 1000)
    post_s = int(post_ms * ap_srate / 1000)

    # Build a per-onset condition label
    # condition_map windows are in seconds; convert to AP samples once
    cond_windows_s = []
    for cond, windows in condition_map.items():
        for s, e in windows:
            cond_windows_s.append((int(s * ap_srate), int(e * ap_srate), cond))

    def _label_onset(onset):
        for s, e, cond in cond_windows_s:
            if s <= onset < e:
                return cond
        return 'unassigned'

    onset_labels = [_label_onset(o) for o in onsets]

    n_unassigned = onset_labels.count('unassigned')
    if n_unassigned:
        print(f"Warning: {n_unassigned}/{len(onsets)} onsets fell outside all condition windows.")

    result = {}
    for shank_id, units in shanks_data.items():
        shank_result = {}
        for cluster_id, unit_data in units.items():
            spikes = unit_data['spike_times']
            trials = []
            trial_conds = []
            for onset, label in zip(onsets, onset_labels):
                mask = (spikes >= onset - pre_s) & (spikes < onset + post_s)
                rel_ms = (spikes[mask] - onset) / ap_srate * 1000.0
                trials.append(rel_ms)
                trial_conds.append(label)
            shank_result[cluster_id] = {
                'trials':           trials,
                'trial_conditions': trial_conds,
                'depth':            unit_data['depth'],
                'shank':            unit_data['shank'],
            }
        result[shank_id] = shank_result

    total_units = sum(len(v) for v in result.values())
    print(f"Rasters computed: {len(onsets)} trials × {total_units} units")
    return result


def compute_depth_rate_timecourse(
    shanks_data,
    condition_map,
    gate_boundaries,
    condition_order=('baseline', 'post_injury'),
    baseline_condition='baseline',
    metric='log2fc',
    agg='median',
    time_bin=10.0,
    depth_bin=100.0,
    pseudocount=None,
    min_rate=0.1,
    min_std=None,
    min_band_rate=1.0,
):
    """Bin every unit's firing rate over time and summarise it by depth bin
    (pooled across shanks), relative to baseline.

    With ``agg='median'`` or ``'mean'``, each unit is normalised to its own
    baseline first, so a depth bin shows how its typical unit changed. With
    ``agg='pooled'``, the units' rates are summed into one population rate
    per depth bin, which is compared with that bin's own baseline rate, so
    the depth bin shows how its total activity changed.

    Parameters
    ----------
    shanks_data : dict
        Output of :func:`~spine_np.data_loading.load_spikes` (not the
        condition-split dict): spike times in samples from the sort start.
    condition_map : dict
        Output of :func:`~spine_np.conditions.build_condition_map` or
        :func:`~spine_np.conditions.build_condition_map_from_times`.
    gate_boundaries : dict
        Output of :func:`~spine_np.conditions.parse_gate_boundaries`; the
        sampling rate is read from here.
    condition_order : sequence of str
        Conditions to include, in time order. The time axis runs from the
        start of the first to the end of the last.
    baseline_condition : str
        Condition whose full duration defines each unit's reference rate.
    metric : {'log2fc', 'zscore'}
        ``'log2fc'`` (default): log2(rate + pc) minus its mean over the
        baseline bins, i.e. fold change vs. the unit's baseline geometric
        mean. Defined for units silent at baseline, so recruited units are
        kept.
        ``'zscore'``: (rate - baseline_mean) / baseline_sd; units silent at
        baseline are dropped.
    agg : {'median', 'mean', 'pooled'}
        How units are combined within a depth bin. Default ``'median'``,
        which is robust to a few units with extreme changes. ``'pooled'``:
        log2((summed rate + pc) / (bin's mean baseline summed rate + pc)),
        i.e. population (multi-unit) activity per depth; fast units weigh
        more. Requires ``metric='log2fc'``.
    time_bin : float
        Time-bin width in seconds. Default 10.
    depth_bin : float
        Depth-bin height in µm. Default 100.
    pseudocount : float, optional
        Hz added to both rates for ``'log2fc'``. Default ``1 / time_bin``
        (one spike per bin), which keeps empty bins of slow units from
        reading as huge drops.
    min_rate : float
        Minimum rate (Hz) to keep a unit. For ``'log2fc'`` the unit's mean
        rate in *any* included condition must reach it, so recruited units
        stay in; for ``'zscore'`` its baseline mean must. Default 0.1.
    min_std : float, optional
        ``'zscore'`` only: floor on each unit's baseline SD (Hz). Default
        ``1 / time_bin``.
    min_band_rate : float
        ``'pooled'`` only: depth bins whose baseline population rate is
        below this (spikes/s) are left blank, since a near-zero baseline
        makes the ratio unstable. Default 1.0.

    Returns
    -------
    dict
        ``values``         (n_depth_bins, n_time_bins) aggregated metric per
                           depth bin; NaN outside the conditions (e.g.
                           between gates) and for depth bins with no units.
        ``time_edges``     seconds, length n_time_bins + 1.
        ``depth_edges``    µm, length n_depth_bins + 1.
        ``n_units``        units per depth bin.
        ``bin_condition``  condition name per time bin (None if outside).
        ``condition_windows``  ``{name: [(start, end), ...]}`` for the plot.
        ``unit_values``    DataFrame (units × time bins) of per-unit metric.
        ``units``          DataFrame of kept units: cluster_id, shank, depth,
                           baseline_mean_hz, and one ``<condition>_hz``
                           column per included condition.
        ``n_excluded``     units dropped by ``min_rate``.
        ``band_rate``      (n_depth_bins, n_time_bins) summed rate (spikes/s)
                           of each depth bin's units.
        ``band_baseline_hz``  each depth bin's mean baseline summed rate.
        plus ``metric``, ``agg``, ``time_bin``, ``depth_bin``.
    """
    if metric not in ('log2fc', 'zscore'):
        raise ValueError("metric must be 'log2fc' or 'zscore'.")
    if agg not in ('median', 'mean', 'pooled'):
        raise ValueError("agg must be 'median', 'mean' or 'pooled'.")
    if agg == 'pooled' and metric != 'log2fc':
        raise ValueError("agg='pooled' requires metric='log2fc'.")
    condition_order = list(condition_order)
    missing = [c for c in condition_order if c not in condition_map]
    if missing:
        raise KeyError(f"Conditions not in condition_map: {missing}")
    if baseline_condition not in condition_order:
        raise ValueError("baseline_condition must be one of condition_order.")

    sRate = next(iter(gate_boundaries.values()))['sRate']
    if pseudocount is None:
        pseudocount = 1.0 / time_bin
    if min_std is None:
        min_std = 1.0 / time_bin

    windows = {c: condition_map[c] for c in condition_order}
    t_start = min(s for w in windows.values() for s, _ in w)
    t_end = max(e for w in windows.values() for _, e in w)
    n_bins = int(np.floor((t_end - t_start) / time_bin))
    time_edges = t_start + np.arange(n_bins + 1) * time_bin

    # A bin belongs to a condition only if it lies fully inside one of its windows
    bin_condition = np.full(n_bins, None, dtype=object)
    for cond, wins in windows.items():
        for s, e in wins:
            inside = (time_edges[:-1] >= s) & (time_edges[1:] <= e)
            bin_condition[inside] = cond
    valid = bin_condition != None  # noqa: E711
    is_base = bin_condition == baseline_condition

    rows, raw_rates, meta = [], [], []
    n_excluded = 0
    for shank_id, units in shanks_data.items():
        for cluster_id, ud in units.items():
            t = np.asarray(ud['spike_times'], dtype=float) / sRate
            rate = np.histogram(t, bins=time_edges)[0] / time_bin
            cond_means = {c: rate[bin_condition == c].mean() for c in condition_order}
            mu = cond_means[baseline_condition]
            keep_rate = max(cond_means.values()) if metric == 'log2fc' else mu
            if keep_rate < min_rate:
                n_excluded += 1
                continue
            if metric == 'log2fc':
                # Reference is the baseline mean in log space (geometric mean),
                # so each unit's baseline centres on 0 even when its bins are
                # sparse or bursty (an arithmetic-mean reference sits above
                # most bins and makes baseline read as 'down').
                v = np.log2(rate + pseudocount)
                v = v - v[is_base].mean()
            else:
                v = (rate - mu) / max(rate[is_base].std(), min_std)
            v[~valid] = np.nan
            rows.append(v)
            raw_rates.append(rate)
            meta.append({'cluster_id': cluster_id, 'shank': shank_id,
                         'depth': float(ud['depth']), 'baseline_mean_hz': mu,
                         **{f'{c}_hz': m for c, m in cond_means.items()}})

    if not rows:
        raise ValueError("No units pass min_rate.")
    units_df = pd.DataFrame(meta)
    unit_values = pd.DataFrame(np.vstack(rows), index=units_df['cluster_id'])

    n_lo = np.floor(units_df['depth'].min() / depth_bin)
    n_hi = max(np.ceil(units_df['depth'].max() / depth_bin), n_lo + 1)
    depth_edges = np.arange(n_lo, n_hi + 0.5) * depth_bin
    # Units exactly on the top edge go in the top bin rather than a new one
    d_idx = np.clip(np.digitize(units_df['depth'].values, depth_edges) - 1,
                    0, len(depth_edges) - 2)

    v_all = unit_values.values
    r_all = np.vstack(raw_rates)
    n_d = len(depth_edges) - 1
    values = np.full((n_d, n_bins), np.nan)
    band_rate = np.full((n_d, n_bins), np.nan)
    band_baseline = np.full(n_d, np.nan)
    n_units = np.zeros(n_d, dtype=int)
    for i in range(n_d):
        sel = d_idx == i
        n_units[i] = sel.sum()
        if not n_units[i]:
            continue
        band_rate[i] = r_all[sel].sum(axis=0)
        band_baseline[i] = band_rate[i, is_base].mean()
        if agg == 'pooled':
            # Population rate of this depth bin vs. its own baseline rate
            if band_baseline[i] >= min_band_rate:
                values[i, valid] = np.log2((band_rate[i, valid] + pseudocount)
                                           / (band_baseline[i] + pseudocount))
        else:
            reduce = np.median if agg == 'median' else np.mean
            values[i, valid] = reduce(v_all[sel][:, valid], axis=0)
    band_rate[:, ~valid] = np.nan
    if agg == 'pooled':
        n_low = int(((n_units > 0) & (band_baseline < min_band_rate)).sum())
        if n_low:
            print(f"{n_low} depth bin(s) blank: baseline population rate < {min_band_rate:g} spikes/s")

    print(f"Depth {metric} timecourse ({agg}): {len(units_df)} units in "
          f"{(n_units > 0).sum()} depth bins × {n_bins} time bins "
          f"({time_bin:g} s); {n_excluded} excluded (< {min_rate} Hz)")

    return {
        'values': values,
        'time_edges': time_edges,
        'depth_edges': depth_edges,
        'n_units': n_units,
        'bin_condition': bin_condition,
        'condition_windows': windows,
        'unit_values': unit_values,
        'units': units_df,
        'n_excluded': n_excluded,
        'band_rate': band_rate,
        'band_baseline_hz': band_baseline,
        'metric': metric,
        'agg': agg,
        'time_bin': time_bin,
        'depth_bin': depth_bin,
    }


MODULATION_CATEGORIES = ['silenced', 'depressed', 'unchanged', 'facilitated', 'recruited']


def _bh_fdr(p):
    """Benjamini-Hochberg adjusted p-values (NaN-safe)."""
    p = np.asarray(p, dtype=float)
    q = np.full_like(p, np.nan)
    ok = ~np.isnan(p)
    n = ok.sum()
    if n:
        order = np.argsort(p[ok])
        ranked = p[ok][order] * n / np.arange(1, n + 1)
        ranked = np.minimum.accumulate(ranked[::-1])[::-1]
        q_ok = np.empty(n)
        q_ok[order] = np.minimum(ranked, 1.0)
        q[ok] = q_ok
    return q


def compute_unit_modulation(
    shanks_data,
    condition_map,
    gate_boundaries,
    baseline_condition='baseline',
    post_condition='post_injury',
    exclude_post_sec=300.0,
    time_bin=10.0,
    alpha=0.05,
    silent_hz=0.0,
    dataset=None,
    include_ids=None,
):
    """Classify each unit's change in firing rate from baseline to post-injury.

    Each unit's spike counts in ``time_bin`` bins are compared between the two
    conditions (two-sided Mann-Whitney U), with Benjamini-Hochberg correction
    across units. Units whose change is not significant are ``'unchanged'``;
    significant units are:

    - ``'silenced'``    baseline rate > ``silent_hz``, post rate <= ``silent_hz``
    - ``'recruited'``   baseline rate <= ``silent_hz``, post rate > ``silent_hz``
    - ``'depressed'``   both active, post < baseline
    - ``'facilitated'`` both active, post > baseline

    Units inactive in both conditions are ``'inactive'`` and should be left
    out of percentages.

    Parameters
    ----------
    shanks_data : dict
        Output of :func:`~spine_np.data_loading.load_spikes` (unsplit).
    condition_map : dict
        Output of :func:`~spine_np.conditions.build_condition_map` or
        :func:`~spine_np.conditions.build_condition_map_from_times`.
    gate_boundaries : dict
        Output of :func:`~spine_np.conditions.parse_gate_boundaries`.
    baseline_condition, post_condition : str
        Conditions to compare.
    exclude_post_sec : float
        Seconds dropped from the start of ``post_condition`` so the acute
        injury transient isn't averaged in. Default 300 (5 min).
    time_bin : float
        Bin width (s) for the per-unit test. Default 10.
    alpha : float
        FDR threshold for a significant change. Default 0.05.
    silent_hz : float
        Rate at or below which a unit counts as silent. Default 0 (no
        spikes at all); raise (e.g. 0.01) to check the result doesn't hinge
        on single stray spikes.
    dataset : str, optional
        Name stored in a ``dataset`` column, for pooling across animals.
    include_ids : iterable, optional
        Only analyse these cluster_ids (e.g. a quality-filtered subset).

    Returns
    -------
    pd.DataFrame
        One row per unit: dataset, cluster_id, shank, depth,
        baseline_rate_hz, post_rate_hz, modulation_index
        ((post - base) / (post + base), NaN if both 0), p, q, category.
        ``df.attrs`` records the windows and parameters used.
    """
    from scipy.stats import mannwhitneyu

    sRate = next(iter(gate_boundaries.values()))['sRate']
    base_wins = list(condition_map[baseline_condition])

    # Drop the first exclude_post_sec of the post condition (across its windows)
    post_wins, skip = [], exclude_post_sec
    for s, e in condition_map[post_condition]:
        cut = min(skip, e - s)
        skip -= cut
        if s + cut < e:
            post_wins.append((s + cut, e))
    if not post_wins:
        raise ValueError("exclude_post_sec removes the whole post condition.")

    def _edges(wins):
        # Bins that fit fully inside each window
        out = []
        for s, e in wins:
            n = int(np.floor((e - s) / time_bin))
            out.append(s + np.arange(n + 1) * time_bin)
        return out

    base_edges, post_edges = _edges(base_wins), _edges(post_wins)
    base_dur = sum(e - s for s, e in base_wins)
    post_dur = sum(e - s for s, e in post_wins)
    keep = None if include_ids is None else set(include_ids)

    rows = []
    for shank_id, units in shanks_data.items():
        for cluster_id, ud in units.items():
            if keep is not None and cluster_id not in keep:
                continue
            t = np.asarray(ud['spike_times'], dtype=float) / sRate
            n_base = sum(((t >= s) & (t < e)).sum() for s, e in base_wins)
            n_post = sum(((t >= s) & (t < e)).sum() for s, e in post_wins)
            base_c = np.concatenate([np.histogram(t, bins=ed)[0] for ed in base_edges])
            post_c = np.concatenate([np.histogram(t, bins=ed)[0] for ed in post_edges])
            if np.ptp(np.concatenate([base_c, post_c])) == 0:
                p = 1.0                      # identical counts everywhere: no change
            else:
                p = mannwhitneyu(base_c, post_c, alternative='two-sided').pvalue
            rows.append({'dataset': dataset, 'cluster_id': cluster_id,
                         'shank': shank_id, 'depth': float(ud['depth']),
                         'baseline_rate_hz': n_base / base_dur,
                         'post_rate_hz': n_post / post_dur, 'p': p})

    df = pd.DataFrame(rows)
    b, a = df['baseline_rate_hz'], df['post_rate_hz']
    with np.errstate(invalid='ignore', divide='ignore'):
        df['modulation_index'] = (a - b) / (a + b)
    active_b, active_a = b > silent_hz, a > silent_hz
    inactive = ~active_b & ~active_a
    df.loc[inactive, 'p'] = np.nan
    df['q'] = _bh_fdr(df['p'])

    sig = df['q'] < alpha
    cat = np.where(a > b, 'facilitated', 'depressed').astype(object)
    cat[(active_b & ~active_a).values] = 'silenced'
    cat[(~active_b & active_a).values] = 'recruited'
    cat[~sig.values] = 'unchanged'
    cat[inactive.values] = 'inactive'
    df['category'] = cat

    df.attrs.update({
        'baseline_windows': base_wins, 'post_windows': post_wins,
        'exclude_post_sec': exclude_post_sec, 'time_bin': time_bin,
        'alpha': alpha, 'silent_hz': silent_hz,
    })
    counts = df['category'].value_counts()
    n = int((~inactive).sum())
    summary = ', '.join(f"{c} {counts.get(c, 0)}" for c in MODULATION_CATEGORIES)
    print(f"{dataset or 'Units'}: {n} active units ({int(inactive.sum())} inactive) | {summary}")
    return df


def assign_depth_zones(depths, span, labels=('deep', 'intermediate', 'shallow')):
    """Split a probe's depth span into equal-length zones.

    Zones are defined on the probe geometry, not on where units happen to
    be, so each zone is a fixed stretch of tissue. With ``depth`` measured
    from the tip, ``labels`` run from the tip upward.

    Parameters
    ----------
    depths : array-like
        Unit depths (µm from tip).
    span : tuple of float
        (min, max) depth of the recording channels, e.g. from
        ``channel_positions.npy``.
    labels : sequence of str
        Zone names from the tip upward; its length sets the number of zones.
        E.g. ``('deep', 'intermediate')`` for halves.

    Returns
    -------
    zones : np.ndarray of str
        Zone label per unit.
    edges : np.ndarray
        Zone boundaries (µm), length ``len(labels) + 1``.
    """
    edges = np.linspace(span[0], span[1], len(labels) + 1)
    idx = np.clip(np.digitize(np.asarray(depths, dtype=float), edges) - 1,
                  0, len(labels) - 1)
    return np.asarray(labels, dtype=object)[idx], edges


def test_zone_modulation(mod_df, zone_col='zone'):
    """Test whether the up / down / unchanged balance differs between zones.

    Chi-square test of independence on a zone × direction table for each
    dataset, where direction collapses the modulation categories into
    down (silenced + depressed), unchanged, and up (facilitated + recruited).

    Parameters
    ----------
    mod_df : pd.DataFrame
        Output of :func:`compute_unit_modulation` with a ``zone_col``
        column (and optionally several datasets concatenated).
    zone_col : str
        Column holding the zone label. Default ``'zone'``.

    Returns
    -------
    pd.DataFrame
        One row per dataset: n units, chi2, dof, p, and Cramér's V
        (effect size, 0 = no difference between zones, 1 = complete).
    """
    from scipy.stats import chi2_contingency

    direction = {'silenced': 'down', 'depressed': 'down', 'unchanged': 'unchanged',
                 'facilitated': 'up', 'recruited': 'up'}
    df = mod_df[mod_df['category'] != 'inactive'].copy()
    df['direction'] = df['category'].map(direction)

    rows = []
    for ds, g in df.groupby('dataset', sort=False):
        table = pd.crosstab(g[zone_col], g['direction'])
        table = table.loc[table.sum(axis=1) > 0, table.sum(axis=0) > 0]
        if min(table.shape) < 2:
            rows.append({'dataset': ds, 'n': len(g), 'chi2': np.nan, 'dof': 0,
                         'p': np.nan, 'cramers_v': np.nan})
            continue
        chi2, p, dof, _ = chi2_contingency(table)
        v = np.sqrt(chi2 / (table.values.sum() * (min(table.shape) - 1)))
        rows.append({'dataset': ds, 'n': len(g), 'chi2': chi2, 'dof': dof,
                     'p': p, 'cramers_v': v})
    return pd.DataFrame(rows)


def compute_baseline_activity(
    shanks_data,
    condition_map,
    gate_boundaries,
    dataset=None,
    baseline_condition='baseline',
    window_sec=None,
):
    """Each unit's firing rate over the baseline condition.

    By default the whole baseline is used. With ``window_sec``, only the
    last ``window_sec`` is used (counting back across gates), e.g. to give
    every recording the same window length.

    Parameters
    ----------
    shanks_data : dict
        Output of :func:`~spine_np.data_loading.load_spikes` (unsplit).
    condition_map : dict
        ``{condition: [(start_sec, end_sec), ...]}``.
    gate_boundaries : dict
        Output of :func:`~spine_np.conditions.parse_gate_boundaries`.
    dataset : str, optional
        Name stored in a ``dataset`` column, for combining recordings.
    baseline_condition : str
        Default ``'baseline'``.
    window_sec : float, optional
        Seconds of baseline to use, counted back from its end. Default None
        (the whole baseline). If the baseline is shorter, all of it is used.

    Returns
    -------
    pd.DataFrame
        One row per unit: dataset, cluster_id, shank, depth, rate_hz.
        ``df.attrs['windows']`` and ``df.attrs['duration_sec']`` record the
        time used.
    """
    sRate = next(iter(gate_boundaries.values()))['sRate']
    wins, remaining = [], float('inf') if window_sec is None else float(window_sec)
    for s, e in sorted(condition_map[baseline_condition], reverse=True):
        if remaining <= 0:
            break
        take = min(remaining, e - s)
        wins.append((e - take, e))
        remaining -= take
    wins = sorted(wins)
    duration = sum(e - s for s, e in wins)

    rows = []
    for shank_id, units in shanks_data.items():
        for cluster_id, ud in units.items():
            t = np.asarray(ud['spike_times'], dtype=float) / sRate
            n = sum(((t >= s) & (t < e)).sum() for s, e in wins)
            rows.append({'dataset': dataset, 'cluster_id': cluster_id, 'shank': shank_id,
                         'depth': float(ud['depth']), 'rate_hz': n / duration})
    df = pd.DataFrame(rows)
    df.attrs.update({'windows': wins, 'duration_sec': duration})
    return df
