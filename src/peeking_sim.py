"""
Reusable simulation code for the peeking-problem analysis.

Core question: if you check an A/B test every day and stop as soon as
p < 0.05, how often do you "find" a significant result when there is no
real effect at all (the null is true)? And can a corrected significance
boundary bring that false-positive rate back down to the nominal 5%?

Everything here is vectorized with numpy so a few thousand simulated
trials run in well under a second.
"""

from __future__ import annotations

import numpy as np
from scipy.stats import norm
from statsmodels.stats.power import NormalIndPower
from statsmodels.stats.proportion import proportion_effectsize, proportions_ztest


def required_sample_size(
    baseline_rate: float,
    mde: float,
    alpha: float = 0.05,
    power: float = 0.8,
) -> int:
    """Required sample size *per group* to detect an absolute effect of
    `mde` on top of `baseline_rate`, at the given alpha/power.

    This is the calculation you do *before* looking at any results.
    """
    effect_size = proportion_effectsize(baseline_rate + mde, baseline_rate)
    analysis = NormalIndPower()
    n = analysis.solve_power(
        effect_size=abs(effect_size), alpha=alpha, power=power, ratio=1.0
    )
    return int(np.ceil(n))


def two_proportion_ztest(
    count1: int, nobs1: int, count2: int, nobs2: int
) -> dict:
    """Two-proportion z-test with a 95% CI on the difference."""
    zstat, pvalue = proportions_ztest([count1, count2], [nobs1, nobs2])

    p1, p2 = count1 / nobs1, count2 / nobs2
    diff = p1 - p2
    se_diff = np.sqrt(p1 * (1 - p1) / nobs1 + p2 * (1 - p2) / nobs2)
    ci_low, ci_high = diff - 1.96 * se_diff, diff + 1.96 * se_diff

    return {
        "p1": p1,
        "p2": p2,
        "diff": diff,
        "ci_low": ci_low,
        "ci_high": ci_high,
        "zstat": zstat,
        "pvalue": pvalue,
    }


def _simulate_daily_cumulative_z(
    baseline_rate: float,
    daily_n_per_group: int,
    n_days: int,
    n_sims: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Simulate `n_sims` trials under the null (both arms = baseline_rate),
    each running for `n_days` days with `daily_n_per_group` new users per
    arm per day.

    Returns an (n_sims, n_days) array of the two-proportion z-statistic
    computed on *cumulative* data as of the end of each day.
    """
    successes_a = rng.binomial(daily_n_per_group, baseline_rate, size=(n_sims, n_days))
    successes_b = rng.binomial(daily_n_per_group, baseline_rate, size=(n_sims, n_days))

    cum_succ_a = np.cumsum(successes_a, axis=1)
    cum_succ_b = np.cumsum(successes_b, axis=1)
    cum_n = daily_n_per_group * np.arange(1, n_days + 1)  # (n_days,)

    p_a = cum_succ_a / cum_n
    p_b = cum_succ_b / cum_n
    p_pool = (cum_succ_a + cum_succ_b) / (2 * cum_n)

    se = np.sqrt(p_pool * (1 - p_pool) * (2 / cum_n))
    with np.errstate(divide="ignore", invalid="ignore"):
        z = (p_a - p_b) / se
    z = np.nan_to_num(z, nan=0.0)  # first day / zero-variance edge case
    return z


def simulate_false_positive_rates(
    baseline_rate: float,
    daily_n_per_group: int,
    n_days: int,
    n_sims: int = 5000,
    alpha: float = 0.05,
    seed: int = 42,
) -> dict:
    """Compare false-positive rates under the null for three strategies:

    - fixed_horizon: test once, at the end of `n_days`
    - naive_peeking: test after every day, stop at the first |z| > z_crit
    - corrected_peeking: same as naive_peeking, but with a per-look
      boundary calibrated (by simulation) so the *overall* false-positive
      rate matches `alpha`

    Returns a dict with the FPRs plus the day-by-day cumulative "ever
    significant by day k" curve for naive and corrected, so it can be
    plotted directly.
    """
    rng = np.random.default_rng(seed)
    z = _simulate_daily_cumulative_z(baseline_rate, daily_n_per_group, n_days, n_sims, rng)

    z_crit_naive = norm.ppf(1 - alpha / 2)
    fixed_horizon_fpr = float(np.mean(np.abs(z[:, -1]) > z_crit_naive))

    naive_sig_by_day = np.abs(z) > z_crit_naive  # (n_sims, n_days)
    naive_ever_sig_cum = np.maximum.accumulate(naive_sig_by_day, axis=1)
    naive_fpr_curve = naive_ever_sig_cum.mean(axis=0)
    naive_peeking_fpr = float(naive_fpr_curve[-1])

    z_crit_corrected = _calibrate_boundary(z, target_fpr=alpha)
    corrected_sig_by_day = np.abs(z) > z_crit_corrected
    corrected_ever_sig_cum = np.maximum.accumulate(corrected_sig_by_day, axis=1)
    corrected_fpr_curve = corrected_ever_sig_cum.mean(axis=0)
    corrected_peeking_fpr = float(corrected_fpr_curve[-1])

    z_crit_bonferroni = norm.ppf(1 - (alpha / n_days) / 2)
    bonferroni_sig_by_day = np.abs(z) > z_crit_bonferroni
    bonferroni_ever_sig_cum = np.maximum.accumulate(bonferroni_sig_by_day, axis=1)
    bonferroni_fpr_curve = bonferroni_ever_sig_cum.mean(axis=0)
    bonferroni_peeking_fpr = float(bonferroni_fpr_curve[-1])

    return {
        "fixed_horizon_fpr": fixed_horizon_fpr,
        "naive_peeking_fpr": naive_peeking_fpr,
        "naive_fpr_curve": naive_fpr_curve,
        "corrected_peeking_fpr": corrected_peeking_fpr,
        "corrected_fpr_curve": corrected_fpr_curve,
        "z_crit_naive": z_crit_naive,
        "z_crit_corrected": z_crit_corrected,
        "bonferroni_peeking_fpr": bonferroni_peeking_fpr,
        "bonferroni_fpr_curve": bonferroni_fpr_curve,
        "z_crit_bonferroni": z_crit_bonferroni,
        "n_days": n_days,
    }


def _calibrate_boundary(
    z: np.ndarray, target_fpr: float, tol: float = 0.0005, max_iter: int = 60
) -> float:
    """Binary-search a *constant* per-look z critical value (a Pocock-style
    boundary) such that P(any day's |z| exceeds it) ~= target_fpr, using
    the already-simulated z-trajectories `z` (n_sims, n_days).
    """
    lo, hi = 1.0, 6.0
    for _ in range(max_iter):
        mid = (lo + hi) / 2
        ever_sig = np.max(np.abs(z) > mid, axis=1).mean()
        if abs(ever_sig - target_fpr) < tol:
            return mid
        if ever_sig > target_fpr:
            lo = mid
        else:
            hi = mid
    return mid
