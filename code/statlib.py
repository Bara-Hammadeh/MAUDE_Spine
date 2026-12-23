#!/usr/bin/env python3
"""statlib.py - the statistical primitives this study is allowed to use.

Every function here is chosen because it makes no assumption MAUDE cannot
support. Nothing in this module estimates a rate, a risk or a hazard.
"""
from __future__ import annotations

import numpy as np
from scipy import stats


# ---------------------------------------------------------------- proportions
def clopper_pearson(k: int, n: int, alpha: float = 0.05) -> tuple[float, float, float]:
    """Exact binomial interval. Returns (proportion, low, high)."""
    if n == 0:
        return (float("nan"),) * 3
    p = k / n
    lo = 0.0 if k == 0 else stats.beta.ppf(alpha / 2, k, n - k + 1)
    hi = 1.0 if k == n else stats.beta.ppf(1 - alpha / 2, k + 1, n - k)
    return p, float(lo), float(hi)


def fmt_pct(k: int, n: int) -> str:
    """"123/456 (27.0%)" with the numerator and denominator always visible."""
    if n == 0:
        return "0/0 (n/a)"
    return f"{k}/{n} ({100.0*k/n:.1f}%)"


# ------------------------------------------------------------- 2x2 comparison
def two_by_two(a: int, b: int, c: int, d: int) -> dict:
    """Compare two groups on one binary outcome.

    a = exposed with outcome, b = exposed without, c = unexposed with,
    d = unexposed without. Fisher exact whenever any expected cell is under 5,
    which under MAUDE sparsity is most of the time.
    """
    table = np.array([[a, b], [c, d]])
    out = {"a": a, "b": b, "c": c, "d": d,
           "n_exposed": a + b, "n_unexposed": c + d}
    out["p_exposed"] = a / (a + b) if a + b else float("nan")
    out["p_unexposed"] = c / (c + d) if c + d else float("nan")

    if min(a + b, c + d) == 0:
        out.update(test="none", p_value=float("nan"), or_=float("nan"),
                   or_low=float("nan"), or_high=float("nan"), zero_cell=True)
        return out

    expected_ok = True
    n = table.sum()
    if n > 0:
        for i in range(2):
            for j in range(2):
                if table[i].sum() * table[:, j].sum() / n < 5:
                    expected_ok = False
    if expected_ok:
        chi2, p, _, _ = stats.chi2_contingency(table, correction=True)
        out.update(test="chi2_yates", p_value=float(p), statistic=float(chi2))
    else:
        _, p = stats.fisher_exact(table)
        out.update(test="fisher_exact", p_value=float(p))

    # Odds ratio with a Woolf interval; Haldane-Anscombe only when a cell is zero.
    zero = 0 in (a, b, c, d)
    aa, bb, cc, dd = (a + .5, b + .5, c + .5, d + .5) if zero else (a, b, c, d)
    or_ = (aa * dd) / (bb * cc)
    se = np.sqrt(1 / aa + 1 / bb + 1 / cc + 1 / dd)
    out.update(or_=float(or_), or_low=float(or_ * np.exp(-1.96 * se)),
               or_high=float(or_ * np.exp(1.96 * se)), zero_cell=zero,
               haldane_corrected=zero)
    return out


# ----------------------------------------------------------- ordinal / trend
def cochran_armitage(counts: np.ndarray, scores: np.ndarray | None = None) -> dict:
    """Trend across an ordered exposure.

    `counts` is 2 x k: row 0 = outcome absent, row 1 = outcome present, columns
    ordered low to high. Used here for recognition setting, which is ordinal.
    """
    counts = np.asarray(counts, dtype=float)
    if counts.shape[0] != 2 or counts.shape[1] < 2:
        return {"test": "cochran_armitage", "p_value": float("nan"), "statistic": float("nan")}
    k = counts.shape[1]
    s = np.arange(k, dtype=float) if scores is None else np.asarray(scores, float)
    n_j = counts.sum(axis=0)
    n = n_j.sum()
    if n == 0:
        return {"test": "cochran_armitage", "p_value": float("nan"), "statistic": float("nan")}
    r_j = counts[1]
    r = r_j.sum()
    p = r / n
    t = float(np.sum(r_j * s) - p * np.sum(n_j * s))
    var = p * (1 - p) * (np.sum(n_j * s ** 2) - (np.sum(n_j * s) ** 2) / n)
    if var <= 0:
        return {"test": "cochran_armitage", "p_value": float("nan"), "statistic": float("nan")}
    z = t / np.sqrt(var)
    return {"test": "cochran_armitage", "statistic": float(z),
            "p_value": float(2 * (1 - stats.norm.cdf(abs(z))))}


# ----------------------------------------------------- distribution location
def mannwhitney(x, y) -> dict:
    x = np.asarray([v for v in x if np.isfinite(v)], float)
    y = np.asarray([v for v in y if np.isfinite(v)], float)
    if len(x) < 3 or len(y) < 3:
        return {"test": "mannwhitney", "p_value": float("nan"), "n_x": len(x), "n_y": len(y)}
    u, p = stats.mannwhitneyu(x, y, alternative="two-sided")
    return {"test": "mannwhitney", "statistic": float(u), "p_value": float(p),
            "n_x": len(x), "n_y": len(y),
            "median_x": float(np.median(x)), "median_y": float(np.median(y)),
            "iqr_x": [float(np.percentile(x, 25)), float(np.percentile(x, 75))],
            "iqr_y": [float(np.percentile(y, 25)), float(np.percentile(y, 75))]}


def hodges_lehmann(x, y, alpha: float = 0.05, max_pairs: int = 4_000_000) -> dict:
    """Median of all pairwise differences, with a distribution-free interval."""
    x = np.asarray([v for v in x if np.isfinite(v)], float)
    y = np.asarray([v for v in y if np.isfinite(v)], float)
    if len(x) < 3 or len(y) < 3:
        return {"estimate": float("nan"), "low": float("nan"), "high": float("nan")}
    if len(x) * len(y) > max_pairs:
        rng = np.random.default_rng(20260903)
        xi = rng.choice(x, size=min(len(x), 2000), replace=False)
        yi = rng.choice(y, size=min(len(y), 2000), replace=False)
    else:
        xi, yi = x, y
    d = np.sort((xi[:, None] - yi[None, :]).ravel())
    est = float(np.median(d))
    m, n = len(xi), len(yi)
    mu = m * n / 2
    sd = np.sqrt(m * n * (m + n + 1) / 12)
    z = stats.norm.ppf(1 - alpha / 2)
    lo_i = int(np.floor(mu - z * sd))
    hi_i = int(np.ceil(mu + z * sd))
    lo_i = max(lo_i, 0)
    hi_i = min(hi_i, len(d) - 1)
    return {"estimate": est, "low": float(d[lo_i]), "high": float(d[hi_i]),
            "n_x": m, "n_y": n}


# ------------------------------------------------------------- multiplicity
def benjamini_hochberg(pvals, q: float = 0.05):
    """BH-adjusted p-values, applied WITHIN a prespecified family."""
    p = np.asarray(pvals, dtype=float)
    ok = np.isfinite(p)
    adj = np.full(p.shape, np.nan)
    if ok.sum() == 0:
        return adj, np.zeros(p.shape, dtype=bool)
    idx = np.where(ok)[0]
    order = idx[np.argsort(p[idx])]
    m = len(order)
    prev = 1.0
    for rank in range(m - 1, -1, -1):
        i = order[rank]
        val = min(prev, p[i] * m / (rank + 1))
        adj[i] = prev = val
    return adj, (adj <= q) & ok


# -------------------------------------------------------------------- kappa
def cohen_kappa(a, b) -> dict:
    """Unweighted Cohen kappa with a normal-approximation interval."""
    a, b = list(a), list(b)
    cats = sorted(set(a) | set(b))
    if len(cats) < 2 or len(a) == 0:
        return {"kappa": float("nan"), "low": float("nan"), "high": float("nan"), "n": len(a)}
    idx = {c: i for i, c in enumerate(cats)}
    k = len(cats)
    m = np.zeros((k, k))
    for x, y in zip(a, b):
        m[idx[x], idx[y]] += 1
    n = m.sum()
    po = np.trace(m) / n
    pe = float((m.sum(0) * m.sum(1)).sum()) / (n * n)
    if abs(1 - pe) < 1e-12:
        return {"kappa": float("nan"), "low": float("nan"), "high": float("nan"),
                "n": int(n), "observed_agreement": float(po)}
    kap = (po - pe) / (1 - pe)
    se = np.sqrt(po * (1 - po) / (n * (1 - pe) ** 2))
    return {"kappa": float(kap), "low": float(kap - 1.96 * se),
            "high": float(kap + 1.96 * se), "n": int(n),
            "observed_agreement": float(po)}


def weighted_kappa(a, b, categories, weights: str = "linear") -> dict:
    """Cohen kappa with linear or quadratic disagreement weights, for ordinal labels.

    ``categories`` fixes the order, so the weight of a disagreement is its
    distance on the scale the plan defines rather than on an alphabetical one.
    """
    a, b = list(a), list(b)
    idx = {c: i for i, c in enumerate(categories)}
    k = len(categories)
    if len(a) == 0 or k < 2:
        return {"kappa": float("nan"), "n": len(a)}
    m = np.zeros((k, k))
    for x, y in zip(a, b):
        m[idx[x], idx[y]] += 1
    n = m.sum()
    i, j = np.indices((k, k))
    d = np.abs(i - j) / (k - 1)
    w = d if weights == "linear" else d ** 2
    exp = np.outer(m.sum(1), m.sum(0)) / n
    den = (w * exp).sum()
    if den == 0:
        return {"kappa": float("nan"), "n": int(n)}
    return {"kappa": float(1 - (w * m).sum() / den), "n": int(n), "weights": weights}


def pabak(a, b, n_categories: int | None = None) -> float:
    """Prevalence- and bias-adjusted kappa, (k * po - 1) / (k - 1).

    Kappa falls when one category dominates even if observed agreement is high,
    the paradox Feinstein and Cicchetti described. PABAK is reported beside it
    so a low kappa on a rare outcome is read for what it is.
    """
    a, b = list(a), list(b)
    if not a:
        return float("nan")
    k = n_categories or max(2, len(set(a) | set(b)))
    po = sum(x == y for x, y in zip(a, b)) / len(a)
    return float((k * po - 1) / (k - 1))


def kappa_bootstrap(a, b, n_boot: int = 2000, seed: int = 20260920,
                    categories=None, weights: str | None = None) -> dict:
    """Percentile bootstrap interval for unweighted or weighted Cohen kappa.

    Records are resampled as pairs, so the dependence between the two readers'
    labels on one record is kept. Resamples in which kappa is undefined (one
    category only) are dropped and counted.
    """
    a, b = np.asarray(list(a), dtype=object), np.asarray(list(b), dtype=object)
    n = len(a)

    def stat(x, y):
        if weights:
            return weighted_kappa(x, y, categories, weights)["kappa"]
        return cohen_kappa(x, y)["kappa"]

    point = stat(a, b)
    if n == 0 or not np.isfinite(point):
        return {"kappa": point, "low": float("nan"), "high": float("nan"),
                "n": int(n), "n_boot": 0, "n_undefined": 0}
    rng = np.random.default_rng(seed)
    vals, undefined = [], 0
    for _ in range(n_boot):
        ix = rng.integers(0, n, n)
        v = stat(a[ix], b[ix])
        if np.isfinite(v):
            vals.append(v)
        else:
            undefined += 1
    lo, hi = (np.percentile(vals, [2.5, 97.5]) if vals else (float("nan"),) * 2)
    return {"kappa": float(point), "low": float(lo), "high": float(hi), "n": int(n),
            "n_boot": int(n_boot), "n_undefined": int(undefined)}


# ------------------------------------------------- classifier metrics
def binary_metrics(y_true, y_pred) -> dict:
    """Sensitivity, specificity, PPV, NPV, F1 with exact intervals."""
    y_true = np.asarray(y_true, dtype=bool)
    y_pred = np.asarray(y_pred, dtype=bool)
    tp = int(np.sum(y_true & y_pred)); fp = int(np.sum(~y_true & y_pred))
    fn = int(np.sum(y_true & ~y_pred)); tn = int(np.sum(~y_true & ~y_pred))
    def rate(k, n):
        p, lo, hi = clopper_pearson(k, n) if n else (float("nan"),) * 3
        return {"value": p, "low": lo, "high": hi, "k": k, "n": n}
    sens = rate(tp, tp + fn); spec = rate(tn, tn + fp)
    ppv = rate(tp, tp + fp); npv = rate(tn, tn + fn)
    f1 = (2 * ppv["value"] * sens["value"] / (ppv["value"] + sens["value"])
          if (ppv["value"] + sens["value"]) else float("nan"))
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn, "n": tp + fp + fn + tn,
            "sensitivity": sens, "specificity": spec, "ppv": ppv, "npv": npv,
            "f1": float(f1), "accuracy": (tp + tn) / max(tp + fp + fn + tn, 1)}


# ---------------------------------------------------- Firth logistic
def firth_logistic(X: np.ndarray, y: np.ndarray, max_iter: int = 60,
                   tol: float = 1e-8) -> dict:
    """Firth penalized logistic regression (Jeffreys prior).

    Used where the maximum likelihood estimate separates or produces an
    implausible coefficient, which sparse MAUDE cells make likely.
    """
    X = np.asarray(X, float); y = np.asarray(y, float)
    n, p = X.shape
    beta = np.zeros(p)
    for _ in range(max_iter):
        eta = X @ beta
        pr = 1.0 / (1.0 + np.exp(-np.clip(eta, -35, 35)))
        w = pr * (1 - pr)
        XW = X * w[:, None]
        info = X.T @ XW
        try:
            inv = np.linalg.pinv(info)
        except np.linalg.LinAlgError:
            break
        # hat values
        h = np.einsum("ij,jk,ik->i", X * np.sqrt(w)[:, None], inv, X * np.sqrt(w)[:, None])
        u = X.T @ (y - pr + h * (0.5 - pr))
        step = inv @ u
        # damp the step so a separated cell cannot send beta to infinity
        norm = np.max(np.abs(step)) if p else 0.0
        if norm > 2.0:
            step *= 2.0 / norm
        beta_new = beta + step
        if np.max(np.abs(beta_new - beta)) < tol:
            beta = beta_new
            break
        beta = beta_new
    eta = X @ beta
    pr = 1.0 / (1.0 + np.exp(-np.clip(eta, -35, 35)))
    w = pr * (1 - pr)
    cov = np.linalg.pinv(X.T @ (X * w[:, None]))
    se = np.sqrt(np.clip(np.diag(cov), 0, None))
    z = np.divide(beta, se, out=np.zeros_like(beta), where=se > 0)
    return {"beta": beta, "se": se, "z": z,
            "p": 2 * (1 - stats.norm.cdf(np.abs(z))),
            "or": np.exp(beta),
            "or_low": np.exp(beta - 1.96 * se),
            "or_high": np.exp(beta + 1.96 * se)}


def has_separation(X: np.ndarray, y: np.ndarray, detail: bool = False):
    """Detect complete or quasi-complete separation.

    Two checks, because either alone misses cases that matter here:

    **Binary columns.** A level whose observations all share one outcome drives its
    coefficient to infinity. The cell-size floor is one, not three: a level with a
    single observation is exactly the sparse case Firth penalization exists for,
    and treating it as safe would let an infinite coefficient reach a table.

    **Any column.** Sorting by the column and finding the outcome perfectly ordered
    means a threshold separates the data, which is separation on a continuous
    predictor. The earlier binary-only check missed this entirely.

    Returns a bool, or with ``detail=True`` a ``(bool, reason)`` pair naming the
    column so a model audit can say why penalization was applied.
    """
    y = np.asarray(y, bool)
    n = len(y)
    if n == 0 or y.all() or (~y).all():
        return (True, "outcome is constant") if detail else True

    for j in range(X.shape[1]):
        col = np.asarray(X[:, j], dtype=float)
        vals = np.unique(col)
        if len(vals) == 1:
            continue
        if len(vals) == 2:
            for v in vals:
                sel = col == v
                k = int(sel.sum())
                if k and (y[sel].all() or (~y[sel]).all()):
                    r = (f"column {j} level {v:g} has {k} observation"
                         f"{'s' if k != 1 else ''}, all with the same outcome")
                    return (True, r) if detail else True
        else:
            order = np.argsort(col, kind="stable")
            ys = y[order]
            # perfectly ordered outcome means some threshold separates the data
            if np.all(ys[:-1] <= ys[1:]) or np.all(ys[:-1] >= ys[1:]):
                r = f"column {j} orders the outcome perfectly, a threshold separates it"
                return (True, r) if detail else True
    return (False, "") if detail else False


# ------------------------------------------- within-cohort reporting comparison
def reporting_comparison(a: int, b: int, c: int, d: int) -> dict:
    """ROR, PRR, chi-square, Fisher and the BCPNN information component for one 2x2.

    a = class with outcome, b = class without, c = other classes with,
    d = other classes without.

    These are comparisons of REPORTING COMPOSITION inside one retrieval. They
    carry no denominator and are never an incidence, a risk or a rate.
    """
    import math
    a, b, c, d = int(a), int(b), int(c), int(d)
    n_exp, n_oth, N = a + b, c + d, a + b + c + d
    zero = 0 in (a, b, c, d)
    ca, cb, cc, cd = (a + .5, b + .5, c + .5, d + .5) if zero else (a, b, c, d)
    z = stats.norm.ppf(0.975)

    ror = (ca * cd) / (cb * cc) if (cb * cc) > 0 else float("inf")
    se = math.sqrt(1 / ca + 1 / cb + 1 / cc + 1 / cd)
    ror_lo, ror_hi = ror * math.exp(-z * se), ror * math.exp(z * se)

    if n_exp and n_oth and (cc + cd) > 0:
        prr = (ca / (ca + cb)) / (cc / (cc + cd))
        se_p = math.sqrt(1 / ca - 1 / (ca + cb) + 1 / cc - 1 / (cc + cd))
        prr_lo, prr_hi = prr * math.exp(-z * se_p), prr * math.exp(z * se_p)
    else:
        prr = prr_lo = prr_hi = float("nan")

    if n_exp and n_oth and (a + c) and (b + d):
        num = (abs(a * d - b * c) - N / 2.0) ** 2 * N
        den = n_exp * n_oth * (a + c) * (b + d)
        chi2 = max(num / den, 0.0) if den else float("nan")
        chi2_p = 1 - stats.chi2.cdf(chi2, 1)
    else:
        chi2 = chi2_p = float("nan")

    _, fisher_p = stats.fisher_exact([[a, b], [c, d]])

    # BCPNN information component, Noren closed-form shrinkage
    E = n_exp * (a + c) / N if N else float("nan")
    ic = math.log2((a + 0.5) / (E + 0.5)) if N else float("nan")
    r = a + 0.5
    ic025 = ic - 3.30 * r ** -0.5 - 2.00 * r ** -1.5
    ic975 = ic + 2.40 * r ** -0.5 - 0.50 * r ** -1.5

    evans = bool(a >= 3 and prr == prr and prr >= 2 and chi2 == chi2 and chi2 >= 4)
    return {"a": a, "b": b, "c": c, "d": d, "N": N,
            "n_class": n_exp, "n_other": n_oth,
            "pct_class": 100.0 * a / n_exp if n_exp else float("nan"),
            "pct_other": 100.0 * c / n_oth if n_oth else float("nan"),
            "ror": ror, "ror_lci": ror_lo, "ror_uci": ror_hi,
            "prr": prr, "prr_lci": prr_lo, "prr_uci": prr_hi,
            "chi2_yates": chi2, "chi2_p": chi2_p, "fisher_p": float(fisher_p),
            "ic": ic, "ic025": ic025, "ic975": ic975, "expected_a": E,
            "zero_cell": zero, "haldane_corrected": zero,
            "small_cell": a < 5, "evans_signal": evans, "ic_signal": bool(ic025 > 0)}
