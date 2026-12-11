"""Incomplete beta formulas for the inverse Tsallis rival loss."""

import numpy as np
from scipy.special import betainc, exprel, hyp2f1


def _fill_beta_cdf_from_log_tail(beta_cdf, p, log_complement, tail_power):
    """Fill NaNs using the Beta(2, b) CDF identity 1 - (1 - p)**b * (1 + b*p).

    When the lower-tail probability is tiny, the two terms in the log upper
    tail can cancel to zero before expm1 sees them.
    """
    cdf_is_nan = np.isnan(beta_cdf)
    with np.errstate(over="ignore"):
        log_upper_tail = (
            tail_power * log_complement[cdf_is_nan] + np.log1p(tail_power * p[cdf_is_nan])
        )
    beta_cdf[cdf_is_nan] = -np.expm1(np.minimum(log_upper_tail, 0))
    return beta_cdf


def _beta_cdf_with_fallback(p, log_complement, tail_power):
    """Use the log-tail calculation if betainc returns NaN at a large exponent."""
    beta_cdf = np.asarray(betainc(2, tail_power, p))
    if np.any(np.isnan(beta_cdf)):
        return _fill_beta_cdf_from_log_tail(beta_cdf, p, log_complement, tail_power)
    return beta_cdf


def _rival_loss_from_beta_cdf(p, log_complement, exponent):
    """Use the beta CDF for exponents at least two, where rounding p to one loses little mass.

    At very large exponents betainc can return NaN, which triggers the log-tail formula.
    """
    tail_power = exponent - 1
    loss_at_one = 1 / tail_power / exponent
    return _beta_cdf_with_fallback(p, log_complement, tail_power) * loss_at_one


def _rival_loss_near_one(log_complement, exponent, loss_at_one):
    """Closed form of the rival loss, written in L = -log(1 - p).

    The formula is L * (exprel((1 - a) * L) - exprel(-a * L)).
    The two exprel terms nearly cancel at small p, and exact p = 1 uses the analytic limit.
    """
    at_one = np.isneginf(log_complement)
    loss = np.full_like(log_complement, loss_at_one)
    neg_log_complement = -log_complement[~at_one]
    loss[~at_one] = neg_log_complement * (
        exprel((1 - exponent) * neg_log_complement) - exprel(-exponent * neg_log_complement)
    )
    return loss


def _rival_loss_below_two(p, log_complement, exponent):
    """Use the series (p**2 / 2) * hyp2f1(2, 2 - a, 3, p) to retain small losses.

    The series converges slowly near p = 1 and loses the tail when p rounds to
    one, so large p uses the closed form in log(1 - p).
    """
    loss = np.asarray(0.5 * p**2 * hyp2f1(2, 2 - exponent, 3, p))
    large = p > 0.5
    loss_at_one = 1 / (exponent - 1) / exponent if exponent > 1 else np.inf
    loss[large] = _rival_loss_near_one(log_complement[large], exponent, loss_at_one)
    return loss


def _rival_loss(log_complement, exponent):
    """Integrate t (1 - t)^(a - 2) from zero to the rival probability p.

    Below a = 2 the integrand diverges at one, so the large-p calculation
    uses log(1 - p) directly. Callers handle the logarithmic case a = 1.
    """
    log_complement = np.asarray(log_complement)
    p = -np.expm1(log_complement)
    if exponent >= 2:
        return _rival_loss_from_beta_cdf(p, log_complement, exponent)
    return _rival_loss_below_two(p, log_complement, exponent)
