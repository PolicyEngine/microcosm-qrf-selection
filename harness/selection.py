"""Same-tree selection test for any target Microcosm's RegimeGatedQRF imputes.

For one donor frame (predictors, chained targets, survey weights) and the
configuration a production stage fits it with (``n_estimators``, ``seed``),
this runs the test ``harness/microcosm_cps.py`` in PolicyEngine/qrf-moop-shortfall ran
on CPS MOOP, for every target and every sign forest:

1. Split the donors into folds (whole households when rows share one). For
   fold k, fit ``RegimeGatedQRF`` on the other folds with the production
   configuration. The fit runs Microcosm's own code with ``_fit_forest``
   replaced by a recorder that draws the weighted bootstrap exactly as the
   real one does (``rng.choice`` with the same arguments, so the RNG stream
   matches) but grows no trees. The gates, regimes, chained columns, forest
   seeds and bootstrap rows therefore equal a real fit's
   (``tests/test_selection.py`` checks this against a real fit).
2. For each sign forest, take that sign's training donors. Grow forests the
   way Microcosm grows its amount forest (``RandomForestQuantileRegressor``
   with ``max_samples_leaf=None`` and every growth parameter at its default,
   read by count pooling) on a weighted bootstrap of one random half of them.
   Fill the same trees with their own in-bag rows (adaptive) and with the
   other half's donors, each carrying survey-weight mass (honest). Swap the
   halves and average.
3. Weight each held-out recipient's estimate by its survey weight times the
   fold gate's probability of that sign, and sum over signs. Adaptive minus
   honest is a total contrast: it carries selection, the splits' use of the
   filling rows' own values, and the two fills' different smoothing of the
   conditional mean, which differs even with the trees held fixed
   (``contrast_parts`` splits it). A recipient no honest donor reaches in any tree keeps its
   adaptive estimate (``complete_honest``), so the difference runs over the
   recipients both fills reach; ``max_empty_adaptive_share`` records how much
   of the adaptive total such recipients hold.

Remedy variants share each half's bootstrap rows and ``random_state``: leaves
of at least 5 or 20 samples (``min_samples_leaf``), per-tree leaf weights
("tree" mode, which is ``predict(weighted_leaves=True)`` under adaptive fills)
and honest fills. With ``quantiles=True`` each variant also reports pinball
loss and coverage of its conditional quantiles on the held-out recipients of
that sign.

Reuses ``qrfdecomp.weighted_bootstrap`` / ``bootstrap_counts`` and
``forest_bias.fill_catchments`` / ``recipient_estimates`` (``harness/vendor``,
byte-identical copies from qrf-moop-shortfall at dba3940) unchanged.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
from quantile_forest import RandomForestQuantileRegressor
from sklearn.ensemble import HistGradientBoostingRegressor

PRIOR = Path(__file__).resolve().parent / "vendor"  # qrf-moop-shortfall@dba3940
sys.path.insert(0, str(PRIOR))

import qrfdecomp as qd  # noqa: E402
from forest_bias import fill_catchments, recipient_estimates  # noqa: E402

N_JOBS = 4
POOL_CHECK_MAX_ROWS = 50_000
TAUS = (0.1, 0.25, 0.5, 0.75, 0.9)
#: ``mean_model`` needs this many held-out donors of a sign; with fewer the
#: smoothing estimate is not made.
MEAN_FIT_MIN_ROWS = 100
MODES = ("pooled", "tree")
FILLS = ("adaptive", "honest")

os.environ.setdefault("POPULACE_FIT_N_JOBS", str(N_JOBS))
os.environ.setdefault("POPULACE_FIT_PREDICT_WORKERS", str(N_JOBS))


# --------------------------------------------------------------------------
# Microcosm's fit, without growing its forests
# --------------------------------------------------------------------------


@dataclass
class ForestRecord:
    """What a real ``_fit_forest`` call would have grown its forest from."""

    seed: int
    selected: np.ndarray  # bootstrap rows, positions within the sign's rows
    n_estimators: int
    max_samples_leaf: object
    n_unique: int


@dataclass
class CapturedTarget:
    regime: str
    columns: tuple[str, ...]
    gate: object | None
    positive: ForestRecord | None
    negative: ForestRecord | None


@dataclass
class CapturedFit:
    weights: np.ndarray | None
    targets: dict[str, CapturedTarget] = field(default_factory=dict)


def _qrf_module():
    import microcosm.fit.qrf as Q

    return Q


def capture_fit(
    table: pd.DataFrame,
    predictors: list[str],
    targets: list[str],
    weights,
    *,
    seed: int,
    n_estimators: int,
    zero_atol: float | None = None,
    max_samples_leaf=None,
) -> CapturedFit:
    """Run ``RegimeGatedQRF.fit`` with forests recorded instead of grown."""
    Q = _qrf_module()
    if zero_atol is None:
        zero_atol = Q.DEFAULT_ZERO_ATOL

    def record_forest(x, y, columns, weights, *, seed, n_estimators, max_samples_leaf, rng):
        # Same draw as Q._weighted_bootstrap: rng.choice(len(x), len(x), p=w/sum(w)).
        if weights is None:
            selected = np.arange(len(x))
        else:
            total = float(weights.sum())
            selected = rng.choice(len(x), size=len(x), replace=True, p=weights / total)
        record = ForestRecord(int(seed), selected, int(n_estimators), max_samples_leaf,
                              int(len(np.unique(y))))
        return Q._Forest(model=record, columns=tuple(columns))

    resolved = Q._resolve_qrf_fit_input(table, list(predictors), list(targets), weights)
    real = Q._fit_forest
    Q._fit_forest = record_forest
    try:
        fitted = Q.RegimeGatedQRF(n_estimators=n_estimators, zero_atol=zero_atol,
                                  max_samples_leaf=max_samples_leaf, seed=seed).fit(
            table, list(predictors), list(targets), weights=weights)
    finally:
        Q._fit_forest = real
    out = CapturedFit(weights=resolved.weights)
    for target in targets:
        tm = fitted._target_models[target]
        out.targets[target] = CapturedTarget(
            regime=tm.regime, columns=tuple(tm.columns), gate=tm.gate,
            positive=None if tm.positive is None else tm.positive.model,
            negative=None if tm.negative is None else tm.negative.model)
    return out


# --------------------------------------------------------------------------
# Forests built Microcosm's way, and their fills
# --------------------------------------------------------------------------


def grow(X, y, seed, n_estimators, min_samples_leaf=1, store_leaf_samples=False):
    """A forest built like Microcosm's amount forest (``qrf.py`` ``_fit_forest``).

    ``min_samples_leaf`` other than 1 is a remedy variant, not Microcosm's
    construction. ``max_samples_leaf`` only decides which leaf samples a
    fitted quantile forest stores, after the trees grow; the fills below read
    leaves from ``apply`` and bootstrap counts, never from stored samples. So
    the forest stores one sample per leaf: with ``None`` quantile-forest pads
    every tree's stored samples to the largest leaf, which on a target with a
    handful of distinct values (pure leaves of tens of thousands of donors)
    runs to tens of gigabytes. Tree structure is identical either way
    (``tests/test_selection.py::test_stored_leaf_samples_leave_trees_unchanged``).
    ``store_leaf_samples=True`` keeps every sample, for the one check that
    calls ``predict``.
    """
    model = RandomForestQuantileRegressor(
        n_estimators=int(n_estimators), max_samples_leaf=None if store_leaf_samples else 1,
        min_samples_leaf=int(min_samples_leaf), random_state=int(seed), n_jobs=N_JOBS)
    return model.fit(np.asarray(X, dtype=np.float64), np.asarray(y, dtype=np.float64))


#: A cumulative share this close below a quantile level counts as reaching it.
TIE_TOLERANCE = 1e-10


def sparse_pool(leaves_fill, mass, leaves_rec, node_counts, mode, level_of, n_levels):
    """Each recipient's normalized weight on each distinct filling value (CSR).

    ``level_of`` gives each filling row's column, the rank of its value among
    the ``n_levels`` distinct values, so each row's entries come out in value
    order once indices are sorted. Filling rows with one value share a column:
    a quantile depends only on the mass at each value, and a near-discrete
    target then costs a handful of columns per recipient, not one per donor.
    """
    n_trees = leaves_fill.shape[1]
    A = None
    for t in range(n_trees):
        m = np.asarray(mass[t], dtype=np.float64)
        nz = m > 0
        lf = leaves_fill[nz, t]
        val = m[nz]
        if mode == "tree":
            M = np.bincount(leaves_fill[:, t], weights=m, minlength=node_counts[t])
            val = val / M[lf]
        F = sp.csr_matrix((val, (lf, level_of[nz])), shape=(node_counts[t], n_levels))
        At = F[leaves_rec[:, t], :]
        A = At if A is None else A + At
    A = A.tocsr()
    A.sum_duplicates()
    A.sort_indices()
    return A


def quantile_metrics(A, y_sorted, y_eval, w_eval, taus=TAUS):
    """Pinball loss and coverage of each row's pooled conditional quantiles.

    A row with no filling mass has no quantiles and scores nothing.
    """
    counts = np.diff(A.indptr)
    if (counts == 0).any():
        keep = counts > 0
        A, y_eval, w_eval = A[keep], y_eval[keep], w_eval[keep]
        counts = np.diff(A.indptr)
    if A.shape[0] == 0:
        return None
    rows = np.arange(A.shape[0])
    rs = np.asarray(A.sum(axis=1)).ravel()
    data = A.data / np.repeat(rs, counts)
    # Each row's running share of its own mass. Taking one unit off at each new
    # row keeps the running sum between 0 and 1, so rounding stays below
    # TIE_TOLERANCE however many rows the pool holds, and an exact tie between
    # two values always resolves to the lower one.
    first, last = A.indptr[:-1], A.indptr[1:] - 1
    steps = data.copy()
    steps[first[1:]] -= 1.0
    running = np.cumsum(steps)
    base = np.concatenate([[0.0], running])[first]
    base[1:] -= 1.0
    key = np.repeat(rows, counts) + (running - np.repeat(base, counts))
    out = {"pinball": {}, "coverage": {}}
    W = w_eval.sum()
    for tau in taus:
        pos = np.searchsorted(key, rows + tau - TIE_TOLERANCE, side="left")
        pos = np.minimum(np.maximum(pos, first), last)
        q = y_sorted[A.indices[pos]]
        loss = (y_eval - q) * (tau - (y_eval < q))
        out["pinball"][str(tau)] = float((w_eval * loss).sum() / W)
        out["coverage"][str(tau)] = float((w_eval * (y_eval <= q)).sum() / W)
    out["mean_pinball"] = float(np.mean(list(out["pinball"].values())))
    return out


def forest_quantiles(values, weights, q):
    """quantile-forest 1.4.2's weighted quantiles at ``q`` (linear interpolation).

    ``calc_weighted_quantile`` in ``_quantile_forest_fast.pyx``: ``values``
    ascending, ``weights`` positive (bootstrap multiplicities for an adaptive
    pool), ``q`` ascending.
    """
    values = np.asarray(values, dtype=np.float64)
    weights = np.asarray(weights, dtype=np.float64)
    q = np.asarray(q, dtype=np.float64)
    n = len(values)
    if n == 1:
        return np.full(len(q), values[0])
    cum = np.cumsum(weights)
    f = cum[-1] + 1.0 - 2.0
    p = q * f + 1.0
    floor = np.maximum(np.searchsorted(cum, p, side="right") - 1, 0)
    ceil = np.minimum(floor + 1, n - 1)
    v_floor, v_ceil = values[floor], values[ceil]
    with np.errstate(divide="ignore", invalid="ignore"):
        p_floor = np.minimum(q, (cum[floor] - 1.0) / f)
        p_ceil = np.maximum(q, (cum[ceil] - 1.0) / f)
        p_ceil = p_floor + (p_ceil - p_floor) / weights[ceil]
        frac = (q - p_floor) / (p_ceil - p_floor)
    out = v_floor + np.clip(np.nan_to_num(frac, nan=0.0), 0.0, 1.0) * (v_ceil - v_floor)
    out = np.where(q >= p_ceil, v_ceil, out)
    out = np.where(v_floor == v_ceil, v_floor, out)
    return np.where(floor >= n - 1, values[n - 1], out)


def expected_draws(A, levels, grid):
    """Each row's expected value under Microcosm's ``draw``, given its pool.

    ``draw`` reads a row's value at a uniform quantile off the straight lines
    joining the forest's predictions on a quantile grid, holding the end values
    beyond the grid (``_interp_rows``, ``qrf.py:232``). The expectation is that
    piecewise-linear curve's integral over 0 to 1. A row with no mass gets NaN.
    """
    grid = np.asarray(grid, dtype=np.float64)
    A = A.tocsr()
    out = np.full(A.shape[0], np.nan)
    for i in range(A.shape[0]):
        lo, hi = A.indptr[i], A.indptr[i + 1]
        if lo == hi:
            continue
        curve = forest_quantiles(levels[A.indices[lo:hi]], A.data[lo:hi], grid)
        out[i] = (grid[0] * curve[0] + (1.0 - grid[-1]) * curve[-1]
                  + float(np.sum(np.diff(grid) * 0.5 * (curve[1:] + curve[:-1]))))
    return out


def fill_forest(model, X_fill, mass, y_fill, X_rec, scale_rec, rows_to_donor, n_donor,
                *, eval_set=None, eval_keep=None, chunk=2000, draw_grid=None):
    """Direct totals (and catchment identity) for one filled forest, both modes.

    Each mode's result carries ``est``, the per-recipient estimates (NaN where
    no tree holds filling mass for the recipient); ``same_tree_sign`` uses them
    and does not store them. ``eval_set`` = (X_eval, y_eval, w_eval) adds
    quantile metrics per mode over the rows ``eval_keep[mode]`` selects
    (default: every row with filling mass, returned as ``eval_keep``, so that
    every fill and variant of a half can score the same rows). ``draw_grid``
    adds ``draw_est``, the pooled mode's expected draw per recipient.
    """
    nodes = [e.tree_.node_count for e in model.estimators_]
    lf, lr = model.apply(X_fill), model.apply(X_rec)
    out = {}
    y_sorted, level_of = np.unique(np.asarray(y_fill, dtype=np.float64), return_inverse=True)
    le = model.apply(eval_set[0]) if eval_set is not None else None
    for mode in MODES:
        with np.errstate(invalid="ignore", divide="ignore"):
            est = recipient_estimates(lf, mass, y_fill, lr, nodes, mode)
        ok = np.isfinite(est)
        direct = float((est[ok] * scale_rec[ok]).sum())
        res = {"total": direct, "n_empty": int((~ok).sum()), "est": est}
        if draw_grid is not None and mode == "pooled":
            res["draw_est"] = expected_draws(
                sparse_pool(lf, mass, lr, nodes, mode, level_of, len(y_sorted)), y_sorted, draw_grid)
        if ok.all():
            c_rows = fill_catchments(lf, mass, lr, scale_rec, nodes, mode)
            via_catchment = float((c_rows * y_fill).sum())
            res["identity_rel_err"] = abs(via_catchment / direct - 1) if direct else 0.0
            res["catchment_sum_over_scale"] = float(c_rows.sum() / scale_rec.sum())
        else:
            # A recipient with no filling mass in any tree has no estimate; the
            # total skips it and the catchment identity is not checked.
            res["identity_rel_err"] = 0.0
            res["catchment_sum_over_scale"] = float("nan")
        if eval_set is not None:
            _, y_eval, w_eval = eval_set
            parts = []
            for start in range(0, len(y_eval), chunk):
                stop = min(start + chunk, len(y_eval))
                A = sparse_pool(lf, mass, le[start:stop], nodes, mode, level_of, len(y_sorted))
                parts.append((A, start, stop))
            # Stack chunks back into one CSR for the metric pass.
            A_all = sp.vstack([p[0] for p in parts]).tocsr()
            keep = np.diff(A_all.indptr) > 0 if eval_keep is None else eval_keep[mode]
            res["eval_keep"] = keep
            res["quantile"] = quantile_metrics(A_all[keep], y_sorted, y_eval[keep], w_eval[keep])
        out[mode] = res
    return out


def recipient_totals(model, X_fill, mass, y_fill, X_rec, scale_rec):
    """Direct totals over another recipient set (no catchments, no quantiles).

    A recipient whose leaves hold no filling mass in any tree gets no estimate
    (NaN in ``est_<mode>``); ``n_empty_<mode>`` counts them.
    """
    nodes = [e.tree_.node_count for e in model.estimators_]
    lf, lr = model.apply(X_fill), model.apply(X_rec)
    out = {}
    for mode in MODES:
        with np.errstate(invalid="ignore", divide="ignore"):
            est = recipient_estimates(lf, mass, y_fill, lr, nodes, mode)
        ok = np.isfinite(est)
        out[mode] = float((est[ok] * scale_rec[ok]).sum())
        out[f"n_empty_{mode}"] = int((~ok).sum())
        out[f"est_{mode}"] = est
    return out


def contrast_parts(model, X_a, mass_a, y_a, m_a, X_b, mass_b, y_b, m_b, X_rec, scale_rec):
    """Split one forest's adaptive-minus-honest total into selection and smoothing.

    ``a`` is the adaptive fill (in-bag rows, bootstrap counts), ``b`` the honest
    fill; ``m_a`` and ``m_b`` give each filling row's conditional mean, or an
    estimate of it (two-dimensional, one column per candidate mean, to split
    against several at once). Every estimate weights donor values, so a fill's total is
    ``sum_j c_j y_j`` with catchments ``c`` that depend on where the rows sit
    and on their masses, never on their values. Over the recipients both fills
    reach (``complete_honest`` gives the others zero contrast):

        contrast  = sum c_a y_a - sum c_b y_b
        selection = sum c_a (y_a - m_a) - sum c_b (y_b - m_b)
        smoothing = sum c_a m_a - sum c_b m_b

    so contrast = selection + smoothing for any ``m``. Take ``m`` as the
    conditional mean given the predictors and the sign, in the survey-weighted
    sense ``mean_model`` fits (E[w y | x, sign] / E[w | x, sign]; REPORT.md
    section 2). Smoothing is then the two fills' different averaging of it.
    Each fill's selection term averages zero when its donors' residuals
    y - m average zero given everything its catchments depend on: positions,
    sign and masses. Adaptive splits break that by steering catchments with
    the donors' own values; holding donors out of split fitting removes that
    route, but survey weights that carry information about y beyond x and the
    sign (an informative design) can still leave the honest term off zero.
    This follows ``forest_bias.py`` in PolicyEngine/qrf-moop-shortfall, which
    splits one fill's error against the truth. The sums run over the
    recipients both fills reach; ``complete_honest`` gives a recipient no
    honest donor reaches its adaptive estimate, so it adds no contrast and no
    part here. Returns, per mode, the three sums and ``reached``.
    """
    nodes = [e.tree_.node_count for e in model.estimators_]
    la, lb, lr = model.apply(X_a), model.apply(X_b), model.apply(X_rec)
    out = {}
    for mode in MODES:
        with np.errstate(invalid="ignore", divide="ignore"):
            reach = np.isfinite(recipient_estimates(lb, mass_b, y_b, lr, nodes, mode))
        c_a = fill_catchments(la, mass_a, lr[reach], scale_rec[reach], nodes, mode)
        c_b = fill_catchments(lb, mass_b, lr[reach], scale_rec[reach], nodes, mode)
        contrast = float(c_a @ y_a - c_b @ y_b)
        smoothing = c_a @ m_a - c_b @ m_b
        if np.ndim(smoothing) == 0:
            smoothing = float(smoothing)
        out[mode] = {"contrast": contrast, "smoothing": smoothing,
                     "selection": contrast - smoothing, "reached": int(reach.sum())}
    return out


class ClippedMean:
    """A fitted regression whose predictions are held to ``[low, high]``."""

    def __init__(self, model, low, high):
        self.model, self.low, self.high = model, float(low), float(high)

    def predict(self, X):
        return np.clip(self.model.predict(np.asarray(X, dtype=np.float64)), self.low, self.high)


def mean_model(X, y, w, seed):
    """An estimate of E[y | x] for one sign's amounts, fitted on donors no tree sees.

    Gradient-boosted trees with a squared-error loss, survey weights as sample
    weights and early stopping on a tenth of the rows, so the fit targets the
    weighted conditional mean E[w y | x] / E[w | x] among the held-out donors
    of the sign. A negative sign's amounts enter as their absolute values
    (``same_tree_sign`` flips them back).

    Predictions are clipped to between zero and the largest fitted amount.
    That is a stability choice, not a property of the conditional mean: at a
    filling row beyond the held-out donors' support the true mean can exceed
    every fitted amount, so the clip can bias the estimate in the tail.
    Squared-error boosting can itself overshoot the amounts it fits a little;
    ``tests/test_contrast_parts.py`` checks, on synthetic data, that the
    unclipped fit stays within twice the largest fitted amount. The real-data
    runs don't record unclipped predictions, so nothing here shows how often
    the clip binds on them.

    An earlier version used a Poisson loss. Its Newton step in a leaf is the
    learning rate times (the leaf's amounts over its predicted means, minus
    one), so a leaf of amounts hundreds of times the current mean steps tens
    of units on the log scale. On the PUF chain and SCF fits its estimates
    overflowed.

    This estimate misses badly on a heavy-tailed synthetic target that two
    predictors fix exactly (``smoothing_check.py``'s heavy-tailed difference
    process). On the real targets ``determined.py`` finds, whose selection is
    zero, its estimated selection runs from near zero to tens of points, the
    largest on a sign with a few hundred held-out donors. So its split of a
    contrast is not established on real data.
    """
    y_abs = np.abs(np.asarray(y, dtype=np.float64))
    model = HistGradientBoostingRegressor(loss="squared_error", learning_rate=0.05, max_iter=400,
                                          early_stopping=True, validation_fraction=0.1,
                                          n_iter_no_change=20, random_state=int(seed))
    model.fit(np.asarray(X, dtype=np.float64), y_abs, sample_weight=np.asarray(w, dtype=np.float64))
    return ClippedMean(model, 0.0, y_abs.max())


def honest_resample(weights, n_trees, rng):
    """Integer masses for an honest half, built as production builds in-bag ones.

    One weighted bootstrap of the half (``_weighted_bootstrap``, ``qrf.py:189``),
    then each tree's own uniform bootstrap of that resample (the forest's
    ``bootstrap=True``). Returns the resample's row indices into the half and
    the counts per tree, shape ``(n_trees, len(weights))``.
    """
    n = len(weights)
    picks = qd.weighted_bootstrap(n, np.asarray(weights, dtype=np.float64), rng)
    counts = np.vstack([np.bincount(rng.integers(0, n, n), minlength=n) for _ in range(n_trees)])
    return picks, counts


def complete_honest(adaptive_est, honest_est, scale):
    """Add to the honest total the recipients no honest donor reaches.

    A recipient whose leaves hold no honest donor in any tree has no honest
    estimate. It keeps its adaptive estimate, so it adds nothing to adaptive
    minus honest: the difference runs over the recipients both fills reach.
    Returns the amount to add to the honest total and those recipients' share
    of the adaptive total (absolute values).
    """
    gap = ~np.isfinite(honest_est)
    if not gap.any():
        return 0.0, 0.0
    added = adaptive_est[gap] * scale[gap]
    denom = float(np.abs(adaptive_est * scale).sum())
    return float(added.sum()), (float(np.abs(added).sum()) / denom if denom else 0.0)


# --------------------------------------------------------------------------
# The same-tree test for one sign forest
# --------------------------------------------------------------------------


def _completed_total(est, fallback, scale):
    """A fill's total, each recipient it does not reach keeping ``fallback``."""
    ok = np.isfinite(est)
    added, _ = complete_honest(fallback, est, scale)
    return float((est[ok] * scale[ok]).sum()) + added


def halves(n, groups, rng):
    """Boolean grow-half mask, whole groups together when ``groups`` is given."""
    if groups is None:
        return rng.random(n) < 0.5
    codes, inverse = np.unique(groups, return_inverse=True)
    return (rng.random(len(codes)) < 0.5)[inverse]


def full_size_forests(X_s, y_s, record, X_rec, scale, leaves, *, eval_set=None, keeps=(),
                      extra=None):
    """The fold's forest at production's size, at each leaf floor.

    The same-tree test grows half-size forests so that an honest half remains,
    so ``remedies.py`` compares every remedy with a half-size adaptive forest.
    This grows the forest production would grow on the fold's training donors:
    every donor of the sign, through the captured bootstrap rows and seed,
    filled as production fills it (in-bag rows, bootstrap counts), with
    ``min_samples_leaf`` at each of ``leaves``. Quantile metrics score the rows
    each half's honest fill reached (``keeps``) and average over the halves, so
    a half-size fill and a full-size forest score the same rows. Tree mode on
    the leaf-1 forest is ``predict(weighted_leaves=True)``.
    """
    rows = record.selected
    n = len(y_s)
    out = {}
    for leaf in leaves:
        model = grow(X_s[rows], y_s[rows], record.seed, record.n_estimators, leaf)
        cnt = qd.bootstrap_counts(model, n)
        runs = [fill_forest(model, X_s[rows], cnt, y_s[rows], X_rec, scale, rows, n,
                            eval_set=eval_set, eval_keep=keep)
                for keep in (keeps or [None])]
        res = {"totals": {m: runs[0][m]["total"] for m in MODES}}
        if eval_set is not None:
            res["quantile"] = {m: _average_metrics([r[m]["quantile"] for r in runs])
                               for m in MODES}
        if extra:
            res["extra"] = {}
            for e, (X_e, scale_e) in extra.items():
                tots = recipient_totals(model, X_s[rows], cnt, y_s[rows], X_e, scale_e)
                res["extra"][e] = {m: tots[m] for m in MODES}
        out[str(leaf)] = res
    return out


def same_tree_sign(X_s, y_s, w_s, X_rec, scale, *, seed, n_estimators, variants=(1,),
                   groups=None, eval_set=None, full_record=None, extra=None, draw_grid=None,
                   full_variants=(), mean_fit=None):
    """Adaptive and honest totals of half-sample forests for one sign.

    Seeds follow ``microcosm_cps.analyse_fold``: halves from
    ``default_rng([seed, 31])``, the k-th half's bootstrap from
    ``default_rng([seed, 7, k])``, forests at ``random_state=seed``.
    ``full_record`` (a ``ForestRecord`` from ``capture_fit``) adds the fold's
    own Microcosm forest, rebuilt from its seed and bootstrap rows.
    ``extra`` maps a name to (X, scale) for further recipient sets (the
    production recipients); the same forests and fills give their totals.
    ``draw_grid`` (Microcosm's quantile grid) adds ``draw_totals``, for the
    first variant: the expected total under production's draw of the adaptive
    fill and of an honest fill with integer masses (``honest``, from
    ``honest_resample``, seeds ``[seed, 17, k]``), that honest fill's pooled mean
    (``honest_mean``), and the survey-weight honest fill's expected draw
    (``honest_weight``). quantile-forest's quantile formula reads masses as
    frequencies, so the curve depends on their scale; bootstrap counts are the
    masses it sees in production, and a fractional survey-weight mass has no
    such scale. A recipient a fill does not reach keeps the adaptive estimate.
    ``full_variants`` adds ``full_size``, the fold's forest at production's size
    at each of those leaf floors (``full_size_forests``).
    ``mean_fit`` = (X, y, w): held-out donors of this sign, which no tree sees.
    It adds ``smoothing``: the first variant's adaptive-minus-honest contrast
    split by ``contrast_parts`` into selection and smoothing, with each filling
    row's conditional mean estimated by ``mean_model`` fitted on those donors
    (``None`` when they number fewer than ``MEAN_FIT_MIN_ROWS``), over the
    held-out recipients and each ``extra`` set.
    """
    n = len(y_s)
    extra = extra or {}
    keeps = []  # per half: the rows its first variant's honest fill reached
    out = {"n": int(n), "variants": {}}
    totals = {v: {f: {m: 0.0 for m in MODES} for f in FILLS} for v in variants}
    xtot = {e: {v: {f: {m: 0.0 for m in MODES} for f in FILLS} for v in variants}
            for e in extra}
    xempty = {e: 0 for e in extra}
    xgap = {e: {m: 0.0 for m in MODES} for e in extra}
    qfit = {v: {f: {m: [] for m in MODES} for f in FILLS} for v in variants}
    identity = 0.0
    empty = {f: {m: 0 for m in MODES} for f in FILLS}
    gap_share = {m: 0.0 for m in MODES}
    draw_totals = {f: 0.0 for f in ("adaptive", "honest", "honest_mean", "honest_weight")}
    half = halves(n, groups, np.random.default_rng([seed, 31]))
    m_s, parts = None, None
    if mean_fit is not None and len(mean_fit[1]) >= MEAN_FIT_MIN_ROWS:
        sign = 1.0 if np.mean(mean_fit[1]) > 0 else -1.0
        m_s = sign * mean_model(*mean_fit, seed).predict(X_s)
        if not np.all(np.isfinite(m_s)):
            raise RuntimeError("mean_model gave a non-finite conditional mean")
        parts = {e: {m: {"contrast": 0.0, "selection": 0.0, "smoothing": 0.0} for m in MODES}
                 for e in ("held_out", *extra)}
    for k, grow_mask in enumerate((half, ~half)):
        idx_g, idx_f = np.flatnonzero(grow_mask), np.flatnonzero(~grow_mask)
        if len(idx_g) == 0 or len(idx_f) == 0:
            raise RuntimeError("an empty half; too few donors for the same-tree test")
        pick_g = idx_g[qd.weighted_bootstrap(len(idx_g), w_s[idx_g],
                                             np.random.default_rng([seed, 7, k]))]
        eval_keep = None  # rows the first variant's honest fill reaches; every fill scores them
        for v in variants:
            model = grow(X_s[pick_g], y_s[pick_g], seed, n_estimators, v)
            cnt = qd.bootstrap_counts(model, len(pick_g))
            mass_f = np.broadcast_to(w_s[idx_f] / w_s[idx_f].mean(),
                                     (model.n_estimators, len(idx_f)))
            grid_v = draw_grid if v == variants[0] else None
            honest = fill_forest(model, X_s[idx_f], mass_f, y_s[idx_f], X_rec, scale,
                                 idx_f, n, eval_set=eval_set, eval_keep=eval_keep, draw_grid=grid_v)
            if eval_set is not None and eval_keep is None:
                eval_keep = {m: honest[m]["eval_keep"] for m in MODES}
            adaptive = fill_forest(model, X_s[pick_g], cnt, y_s[pick_g], X_rec, scale,
                                   pick_g, n, eval_set=eval_set, eval_keep=eval_keep,
                                   draw_grid=grid_v)
            fills = {"adaptive": adaptive, "honest": honest}
            if m_s is not None and v == variants[0]:
                sets = {"held_out": (X_rec, scale), **extra}
                for e, (X_e, scale_e) in sets.items():
                    split = contrast_parts(model, X_s[pick_g], cnt, y_s[pick_g], m_s[pick_g],
                                           X_s[idx_f], mass_f, y_s[idx_f], m_s[idx_f], X_e, scale_e)
                    for m in MODES:
                        for part in ("contrast", "selection", "smoothing"):
                            parts[e][m][part] += 0.5 * split[m][part]
            if grid_v is not None:
                picks, counts = honest_resample(w_s[idx_f], model.n_estimators,
                                                np.random.default_rng([seed, 17, k]))
                boot = fill_forest(model, X_s[idx_f[picks]], counts, y_s[idx_f[picks]],
                                   X_rec, scale, idx_f[picks], n, draw_grid=grid_v)["pooled"]
                a_mean, a_draw = adaptive["pooled"]["est"], adaptive["pooled"]["draw_est"]
                for name, (est, fallback) in {"adaptive": (a_draw, a_draw),
                                              "honest": (boot["draw_est"], a_draw),
                                              "honest_mean": (boot["est"], a_mean),
                                              "honest_weight": (honest["pooled"]["draw_est"],
                                                                a_draw)}.items():
                    draw_totals[name] += 0.5 * _completed_total(est, fallback, scale)
            for m in MODES:
                added, share = complete_honest(adaptive[m]["est"], honest[m]["est"], scale)
                honest[m]["total"] += added
                gap_share[m] = max(gap_share[m], share)
            for f in FILLS:
                for m in MODES:
                    totals[v][f][m] += 0.5 * fills[f][m]["total"]
                    identity = max(identity, fills[f][m]["identity_rel_err"])
                    empty[f][m] = max(empty[f][m], fills[f][m]["n_empty"])
                    if eval_set is not None:
                        qfit[v][f][m].append(fills[f][m]["quantile"])
            for e, (X_e, scale_e) in extra.items():
                tots = {"adaptive": recipient_totals(model, X_s[pick_g], cnt, y_s[pick_g],
                                                     X_e, scale_e),
                        "honest": recipient_totals(model, X_s[idx_f], mass_f, y_s[idx_f],
                                                   X_e, scale_e)}
                for m in MODES:
                    added, share = complete_honest(tots["adaptive"][f"est_{m}"],
                                                   tots["honest"][f"est_{m}"], scale_e)
                    tots["honest"][m] += added
                    xgap[e][m] = max(xgap[e][m], share)
                    for f in FILLS:
                        xtot[e][v][f][m] += 0.5 * tots[f][m]
                        xempty[e] = max(xempty[e], tots[f][f"n_empty_{m}"])
        if eval_keep is not None:
            keeps.append(eval_keep)
    for v in variants:
        rec = {"totals": totals[v]}
        if eval_set is not None:
            rec["quantile"] = {
                f: {m: _average_metrics(qfit[v][f][m]) for m in MODES} for f in FILLS}
        out["variants"][str(v)] = rec
    out["identity_max_rel_err"] = identity
    out["max_empty_recipients"] = empty
    out["max_empty_adaptive_share"] = gap_share
    if draw_grid is not None:
        out["draw_totals"] = draw_totals
    if mean_fit is not None:
        out["smoothing"] = (None if parts is None else
                            {"n_fit": int(len(mean_fit[1])), **parts})
    if full_record is not None:
        # The pooled-mean cross-check calls quantile-forest's own ``predict``,
        # which reads stored leaf samples; it runs where storing them is cheap.
        check = len(full_record.selected) <= POOL_CHECK_MAX_ROWS
        model = grow(X_s[full_record.selected], y_s[full_record.selected],
                     full_record.seed, full_record.n_estimators, store_leaf_samples=check)
        cnt = qd.bootstrap_counts(model, n)
        full = fill_forest(model, X_s[full_record.selected], cnt, y_s[full_record.selected],
                           X_rec, scale, full_record.selected, n, draw_grid=draw_grid)
        out["own_forest"] = {m: full[m]["total"] for m in MODES}
        if draw_grid is not None:
            ok = np.isfinite(full["pooled"]["draw_est"])
            out["own_forest_draw_total"] = float((full["pooled"]["draw_est"][ok] * scale[ok]).sum())
        out["own_forest_pool_mean_check"] = (float(
            (scale * np.asarray(model.predict(X_rec, quantiles="mean"))).sum())
            if check else None)
        own_extra = {e: recipient_totals(model, X_s[full_record.selected], cnt,
                                         y_s[full_record.selected], X_e, scale_e)
                     for e, (X_e, scale_e) in extra.items()}
        if full_variants:
            out["full_size"] = full_size_forests(X_s, y_s, full_record, X_rec, scale, full_variants,
                                                 eval_set=eval_set, keeps=keeps, extra=extra)
    else:
        own_extra = {}
    if extra:
        out["extra"] = {e: {"variants": {str(v): {"totals": xtot[e][v]} for v in variants},
                            "own_forest": {m: own_extra[e][m] for m in MODES}
                            if e in own_extra else None,
                            "max_empty": xempty[e],
                            "max_empty_adaptive_share": xgap[e]} for e in extra}
    return out


def _average_metrics(items):
    items = [it for it in items if it is not None]
    if not items:
        return None
    out = {"pinball": {}, "coverage": {}}
    for key in ("pinball", "coverage"):
        for tau in items[0][key]:
            out[key][tau] = float(np.mean([it[key][tau] for it in items]))
    out["mean_pinball"] = float(np.mean([it["mean_pinball"] for it in items]))
    return out


# --------------------------------------------------------------------------
# A whole stage: folds x targets x signs
# --------------------------------------------------------------------------


def assign_folds(n, groups, k, seed):
    """Fold per row; whole groups share a fold."""
    rng = np.random.default_rng([int(seed), 5])
    if groups is None:
        return rng.integers(0, k, size=n)
    codes, inverse = np.unique(groups, return_inverse=True)
    return rng.integers(0, k, size=len(codes))[inverse]


def sign_probability(gate, X, sign):
    classes = list(np.asarray(gate.classes_).tolist())
    return np.asarray(gate.predict_proba(X))[:, classes.index(sign)]


def analyse_fold(table, predictors, targets, weights, *, train, rec, seed, n_estimators,
                 groups=None, variants=(1,), quantiles=False, only=None, zero_atol=None,
                 max_samples_leaf=None, log=print, production=None, draw_grid=None,
                 full_variants=(), smoothing=False):
    """One fold: capture Microcosm's fit on ``train``; test every target on ``rec``.

    ``production`` = (table, weights): the stage's production recipients, with
    the predictor columns and each target's production draw (the values a
    chained target conditions on). The same forests then also give totals over
    them, with each recipient's amount weighted by the fold gate's probability.
    ``smoothing`` fits ``mean_model`` on each sign's held-out donors and splits
    every contrast into selection and smoothing (``same_tree_sign``); it skips
    the fold's own forest, which the split does not need.
    """
    Q = _qrf_module()
    zero_atol = Q.DEFAULT_ZERO_ATOL if zero_atol is None else zero_atol
    t0 = time.time()
    train_table = table.loc[train].reset_index(drop=True)
    rec_table = table.loc[rec].reset_index(drop=True)
    if isinstance(weights, str):
        w_all = table[weights].to_numpy(dtype=np.float64)
        w_train_spec = weights
    else:
        w_all = np.asarray(weights, dtype=np.float64)
        w_train_spec = w_all[train]
    w_rec = w_all[rec]
    # A sign class with one training donor cannot pass the gate's early-stopping
    # split (HistGradientBoostingClassifier stratifies its validation split once
    # a fit has more than 10,000 rows), so Microcosm's fit raises. Production
    # never meets this on its full donor set; a training fold can, for a target
    # with two or three donors of one sign. Such a target leaves this fold's fit
    # (the others keep their order) and the fold records why. Later targets in
    # the chain then lose its column as a feature in that fold; it is nearly
    # all zeros (one donor of a sign), so the forests barely change.
    gate_skips = {}
    if len(train_table) > 10_000:
        for target in targets:
            y = train_table[target].to_numpy(dtype=np.float64)
            labels = np.where(y > zero_atol, 1, np.where(y < -zero_atol, -1, 0))
            _, counts = np.unique(labels, return_counts=True)
            if len(counts) > 1 and counts.min() == 1:
                gate_skips[target] = ("a sign class with one training donor in this fold; "
                                      "the gate's stratified early-stopping split cannot fit")
    fit_targets = [t for t in targets if t not in gate_skips]
    captured = capture_fit(train_table, predictors, fit_targets, w_train_spec, seed=seed,
                           n_estimators=n_estimators, zero_atol=zero_atol,
                           max_samples_leaf=max_samples_leaf)
    w_train = captured.weights
    if w_train is None:
        w_train = np.ones(len(train_table))
    g_train = None if groups is None else np.asarray(groups)[train]
    log(f"  fit captured in {time.time() - t0:.0f}s")
    out = {"n_train": int(train.sum()), "n_rec": int(rec.sum()), "targets": {}}
    for target in targets:
        if only is not None and target not in only:
            continue
        if target in gate_skips:
            out["targets"][target] = {"regime": "gate_unfittable_in_fold",
                                      "signs": {"gate": {"skipped": gate_skips[target]}}}
            log(f"  {target}: not measured in this fold: {gate_skips[target]}")
            continue
        ct = captured.targets[target]
        y_train = train_table[target].to_numpy(dtype=np.float64)
        y_rec = rec_table[target].to_numpy(dtype=np.float64)
        rec_out = {
            "regime": ct.regime,
            "reported": float((w_rec * y_rec).sum()),
            "reported_abs": float((w_rec * np.abs(y_rec)).sum()),
            "reported_pos": float((w_rec * np.where(y_rec > zero_atol, y_rec, 0)).sum()),
            "reported_neg": float((w_rec * np.where(y_rec < -zero_atol, y_rec, 0)).sum()),
            "n_unique_train": int(len(np.unique(y_train))),
            "signs": {},
        }
        if production is not None:
            p_table, p_w = production
            drawn = p_table[target].to_numpy(dtype=np.float64)
            rec_out["production"] = {"drawn_total": float((p_w * drawn).sum()),
                                     "drawn_abs": float((p_w * np.abs(drawn)).sum()),
                                     "n": int(len(drawn))}
        if ct.regime == Q.Regime.DEGENERATE_ZERO:
            out["targets"][target] = rec_out
            continue
        cols = list(ct.columns)
        X_train = train_table[cols].to_numpy(dtype=np.float64)
        X_rec = rec_table[cols].to_numpy(dtype=np.float64)
        X_prod = (None if production is None
                  else production[0][cols].to_numpy(dtype=np.float64))
        for sign, record in ((1, ct.positive), (-1, ct.negative)):
            if record is None:
                continue
            mask = y_train > zero_atol if sign == 1 else y_train < -zero_atol
            extra = {}
            if ct.regime in (Q.Regime.POSITIVE_ONLY, Q.Regime.NEGATIVE_ONLY):
                mask = np.ones(len(y_train), dtype=bool)
                p = np.ones(len(y_rec))
                if X_prod is not None:
                    extra["production"] = (X_prod, production[1].copy())
            else:
                p = sign_probability(ct.gate, X_rec, sign)
                if X_prod is not None:
                    extra["production"] = (X_prod, production[1]
                                           * sign_probability(ct.gate, X_prod, sign))
            scale = w_rec * p
            X_s, y_s, w_s = X_train[mask], y_train[mask], w_train[mask]
            eval_set = None
            if quantiles:
                emask = y_rec > zero_atol if sign == 1 else y_rec < -zero_atol
                if emask.sum() >= 5:
                    eval_set = (X_rec[emask], y_rec[emask], w_rec[emask])
            mean_fit = None
            if smoothing:
                fmask = y_rec > zero_atol if sign == 1 else y_rec < -zero_atol
                mean_fit = (X_rec[fmask], y_rec[fmask], w_rec[fmask])
            unique_y = len(np.unique(y_s))
            res = {"n_unique": int(unique_y), "p_weighted_share": float(np.average(p, weights=w_rec))}
            if unique_y == 1:
                # A constant forest: every fill returns the one value.
                value = float(y_s[0])
                res["own_forest"] = {m: float((scale * value).sum()) for m in MODES}
                res.update({"constant_value": value, "variants": {
                    str(v): {"totals": {f: {m: float((scale * value).sum()) for m in MODES}
                                        for f in FILLS}} for v in variants}})
                if extra:
                    pt = float((extra["production"][1] * value).sum())
                    res["extra"] = {"production": {
                        "variants": {str(v): {"totals": {f: {m: pt for m in MODES}
                                                         for f in FILLS}} for v in variants},
                        "own_forest": {m: pt for m in MODES}, "max_empty": 0}}
                if full_variants:
                    res["full_size"] = {str(v): {"totals": dict(res["own_forest"])}
                                        for v in full_variants}
                    if extra:
                        for entry in res["full_size"].values():
                            entry["extra"] = {"production": {m: pt for m in MODES}}
                if smoothing:
                    zero = {m: {"contrast": 0.0, "selection": 0.0, "smoothing": 0.0} for m in MODES}
                    res["smoothing"] = {"n_fit": int(len(mean_fit[1])), "held_out": zero,
                                        **{e: zero for e in extra}}
            else:
                try:
                    res.update(same_tree_sign(
                        X_s, y_s, w_s, X_rec, scale, seed=seed, n_estimators=n_estimators,
                        variants=variants, groups=None if g_train is None else g_train[mask],
                        eval_set=eval_set, full_record=None if smoothing else record,
                        extra=extra, draw_grid=draw_grid, full_variants=full_variants,
                        mean_fit=mean_fit))
                except RuntimeError as exc:
                    # Too few donors of this sign to split into two non-empty
                    # halves: the test cannot run, and the target is reported
                    # as unmeasured with its donor count.
                    res["skipped"] = f"{exc} (n={int(mask.sum())} donors of sign {sign})"
            rec_out["signs"][str(sign)] = res
        out["targets"][target] = rec_out
        if any("skipped" in s for s in rec_out["signs"].values()):
            log(f"  {target}: {ct.regime}, not measured: "
                + "; ".join(s["skipped"] for s in rec_out["signs"].values() if "skipped" in s)
                + f" ({time.time() - t0:.0f}s)")
            continue
        variant = str(variants[0])
        sel = sum(s["variants"][variant]["totals"]["adaptive"]["pooled"]
                  - s["variants"][variant]["totals"]["honest"]["pooled"]
                  for s in rec_out["signs"].values())
        denom = rec_out["reported"] if rec_out["reported"] else float("nan")
        msg = f"  {target}: {ct.regime}, contrast {100 * sel / denom:+.2f}% of reported"
        if production is not None and rec_out["signs"]:
            psel = sum(s["extra"]["production"]["variants"][variant]["totals"]["adaptive"]["pooled"]
                       - s["extra"]["production"]["variants"][variant]["totals"]["honest"]["pooled"]
                       for s in rec_out["signs"].values())
            pden = rec_out["production"]["drawn_total"] or float("nan")
            msg += f"; production {100 * psel / pden:+.2f}% of drawn"
        log(f"{msg} ({time.time() - t0:.0f}s)")
    out["seconds"] = time.time() - t0
    return out


def thin_train(train, groups, fraction, seed, fold):
    """Keep a random share of a fold's training rows, whole groups together."""
    rng = np.random.default_rng([int(seed), 77, int(fold)])
    idx = np.flatnonzero(train)
    if groups is None:
        keep = rng.random(len(idx)) < fraction
    else:
        codes, inverse = np.unique(np.asarray(groups)[idx], return_inverse=True)
        keep = (rng.random(len(codes)) < fraction)[inverse]
    out = np.zeros(len(train), dtype=bool)
    out[idx[keep]] = True
    return out


def _canonical_sha256(value) -> str:
    """sha256 of canonical JSON; NaN compares equal to itself, unlike in ==."""
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def run_stage(name, table, predictors, targets, weights, *, seed, n_estimators, out_path,
              groups=None, folds=5, variants=(1,), quantiles=False, only=None,
              fold_ids=None, fold_seeds=None, max_samples_leaf=None, meta=None,
              production=None, train_fraction=1.0, draw_grid=None, full_variants=(),
              smoothing=False, zero_atol=None):
    """All folds of one stage; resumable (finished folds are kept).

    ``train_fraction`` below 1 thins each fold's training donors first. The
    scaling check uses it to see how selection moves with the donor count.
    """
    out_path = Path(out_path)
    fold_id_hash = (None if fold_ids is None else
                    hashlib.sha256(np.asarray(fold_ids, dtype=np.int64).tobytes()).hexdigest())
    settings = {"fold_count": folds, "only": None if only is None else sorted(set(only)),
                "max_samples_leaf": max_samples_leaf, "zero_atol": zero_atol,
                "production": production is not None,
                "draw_grid": None if draw_grid is None else np.asarray(draw_grid).tolist(),
                "full_variants": list(full_variants), "smoothing": smoothing,
                "fold_ids_sha256": fold_id_hash,
                "fold_seeds": None if fold_seeds is None else np.asarray(fold_seeds).tolist()}
    header = {"stage": name, "meta": meta or {}, "predictors": list(predictors),
              "targets": list(targets), "seed": int(seed), "n_estimators": int(n_estimators),
              "variants": list(variants), "quantiles": bool(quantiles),
              "train_fraction": float(train_fraction)}
    if out_path.exists():
        doc = json.loads(out_path.read_text())
        if _canonical_sha256(
            {"settings": doc.get("settings"), **{k: doc.get(k) for k in header}}
        ) != _canonical_sha256({"settings": settings, **header}):
            raise ValueError(f"{out_path}: cannot verify matching run settings. Use a new --tag.")
    else:
        doc = {**header, "settings": settings, "folds": []}
    done = {f["fold"] for f in doc["folds"]}
    if fold_ids is None:
        fold_ids = assign_folds(len(table), groups, folds, seed)
    for k in range(folds):
        if k in done:
            continue
        print(f"{name}: fold {k}", flush=True)
        fold_seed = int(seed) + k if fold_seeds is None else int(fold_seeds[k])
        train = fold_ids != k
        if train_fraction < 1.0:
            train = thin_train(train, groups, train_fraction, seed, k)
        res = analyse_fold(table, predictors, targets, weights, train=train,
                           rec=fold_ids == k, seed=fold_seed, n_estimators=n_estimators,
                           groups=groups, variants=variants, quantiles=quantiles, only=only,
                           max_samples_leaf=max_samples_leaf, zero_atol=zero_atol,
                           log=lambda s: print(s, flush=True), production=production,
                           draw_grid=draw_grid, full_variants=full_variants,
                           smoothing=smoothing)
        res["fold"] = k
        res["seed"] = fold_seed
        doc["folds"].append(res)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(doc, indent=1))
    return doc


# --------------------------------------------------------------------------
# Summaries
# --------------------------------------------------------------------------


def summarize(doc, variant="1"):
    """Per target: selection and remedies as % of the fold's reported total."""
    rows = []
    targets = doc["targets"]
    for target in targets:
        per_fold = []
        seen, skipped = 0, []
        for f in doc["folds"]:
            t = f["targets"].get(target)
            if t is None:
                continue  # excluded by ``only``: not run in this fold
            seen += 1
            if not t["signs"]:
                per_fold.append(None)
                continue
            if any("skipped" in s for s in t["signs"].values()):
                skipped.extend(s["skipped"] for s in t["signs"].values() if "skipped" in s)
                per_fold.append(None)
                continue
            agg = {}
            for v in t["signs"][next(iter(t["signs"]))]["variants"]:
                for fill in FILLS:
                    for m in MODES:
                        agg[(v, fill, m)] = sum(s["variants"][v]["totals"][fill][m]
                                                for s in t["signs"].values())
            own = {m: sum(s.get("own_forest", {}).get(m, np.nan) for s in t["signs"].values())
                   for m in MODES}
            if all("extra" in s for s in t["signs"].values()):
                for v_ in t["signs"][next(iter(t["signs"]))]["variants"]:
                    for fill in FILLS:
                        for m in MODES:
                            agg[("prod", v_, fill, m)] = sum(
                                s["extra"]["production"]["variants"][v_]["totals"][fill][m]
                                for s in t["signs"].values())
                for m in MODES:
                    own[("prod", m)] = sum(
                        (s["extra"]["production"]["own_forest"] or {}).get(m, np.nan)
                        for s in t["signs"].values())
            per_fold.append((t, agg, own))
        live = [p for p in per_fold if p is not None]
        if not seen:
            rows.append({"target": target, "regime": "not_run"})
            continue
        if not live:
            rows.append({"target": target,
                         "regime": "too_few_donors" if skipped else "degenerate_zero",
                         "note": skipped[0] if skipped else None})
            continue
        t0 = live[0][0]

        def pct(fn):
            # A fold whose denominator is zero (no positive donor of the target
            # in the held-out fold) has no percentage; the mean and standard
            # error run over the folds that have one.
            with np.errstate(divide="ignore", invalid="ignore"):
                vals = []
                for t, agg, own in live:
                    try:
                        vals.append(fn(t, agg, own))
                    except ZeroDivisionError:
                        vals.append(np.nan)
            vals = np.asarray(vals, dtype=np.float64)
            vals = vals[np.isfinite(vals)]
            if len(vals) == 0:
                return float("nan"), float("nan")
            return float(vals.mean()), (float(vals.std(ddof=1) / np.sqrt(len(vals)))
                                        if len(vals) > 1 else float("nan"))

        row = {"target": target, "regime": t0["regime"], "folds": len(live),
               "reported_total_mean": float(np.mean([t["reported"] for t, _, _ in live])),
               "reported_abs_mean": float(np.mean([t["reported_abs"] for t, _, _ in live])),
               "signs_skipped": len(skipped)}
        v = variant
        for m in MODES:
            row[f"sel_{m}"], row[f"sel_{m}_se"] = pct(
                lambda t, a, o, m=m: 100 * (a[(v, "adaptive", m)] - a[(v, "honest", m)]) / t["reported"])
            row[f"sel_{m}_abs"], row[f"sel_{m}_abs_se"] = pct(
                lambda t, a, o, m=m: 100 * (a[(v, "adaptive", m)] - a[(v, "honest", m)]) / t["reported_abs"])
        # Adaptive relative to honest fills of the same trees: a ratio of two
        # model totals, stable when a small held-out fold reports a total near
        # zero (rare targets), where the share of the reported total explodes.
        row["sel_vs_honest"], row["sel_vs_honest_se"] = pct(
            lambda t, a, o: 100 * (a[(v, "adaptive", "pooled")] / a[(v, "honest", "pooled")] - 1))
        row["own_vs_reported"], row["own_vs_reported_se"] = pct(
            lambda t, a, o: 100 * (o["pooled"] / t["reported"] - 1))
        row["adaptive_vs_reported"], row["adaptive_vs_reported_se"] = pct(
            lambda t, a, o: 100 * (a[(v, "adaptive", "pooled")] / t["reported"] - 1))
        row["honest_vs_reported"], row["honest_vs_reported_se"] = pct(
            lambda t, a, o: 100 * (a[(v, "honest", "pooled")] / t["reported"] - 1))
        if all(("prod", v, "adaptive", "pooled") in a for _, a, _ in live):
            row["prod_drawn_total"] = live[0][0]["production"]["drawn_total"]
            row["prod_drawn_abs"] = live[0][0]["production"]["drawn_abs"]
            for m in MODES:
                row[f"prod_sel_{m}"], row[f"prod_sel_{m}_se"] = pct(
                    lambda t, a, o, m=m: 100 * (a[("prod", v, "adaptive", m)]
                                                - a[("prod", v, "honest", m)])
                    / t["production"]["drawn_total"])
                row[f"prod_sel_{m}_abs"], row[f"prod_sel_{m}_abs_se"] = pct(
                    lambda t, a, o, m=m: 100 * (a[("prod", v, "adaptive", m)]
                                                - a[("prod", v, "honest", m)])
                    / t["production"]["drawn_abs"])
            row["prod_sel_vs_honest"], row["prod_sel_vs_honest_se"] = pct(
                lambda t, a, o: 100 * (a[("prod", v, "adaptive", "pooled")]
                                       / a[("prod", v, "honest", "pooled")] - 1))
            row["prod_own_vs_drawn"], row["prod_own_vs_drawn_se"] = pct(
                lambda t, a, o: 100 * (o[("prod", "pooled")] / t["production"]["drawn_total"] - 1))
            row["prod_honest_vs_drawn"], row["prod_honest_vs_drawn_se"] = pct(
                lambda t, a, o: 100 * (a[("prod", v, "honest", "pooled")]
                                       / t["production"]["drawn_total"] - 1))
        rows.append(row)
    return pd.DataFrame(rows)
