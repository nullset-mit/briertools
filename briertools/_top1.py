"""Dirichlet-averaged top-1 error."""

import numpy as np
from scipy.integrate import quad
from scipy.special import (
    betainc, betaincc, expit, gammainc, gammaincc, gammainccinv, gammaincinv,
    gammaln, log_expit,
)

from ._multiclass import _MulticlassScorer, _weighted_loss


def _log_gamma_cdfs(shapes, log_cutoffs):
    """Compute log CDFs from Gamma survival probabilities to retain small tails.

    For tiny cutoffs x, log CDF ≈ a log(x) - log Gamma(a + 1), even when x
    underflows.
    """
    with np.errstate(divide="ignore", over="ignore"):
        log_cdfs = np.log1p(-gammaincc(shapes, np.exp(log_cutoffs)))
    tiny = log_cutoffs < -700
    log_cdfs[tiny] = shapes[tiny] * log_cutoffs[tiny] - gammaln(shapes[tiny] + 1)
    return log_cdfs


def _conditional_top1_error(true_weight, other_shapes, log_ratios):
    """Given the true weight, multiply the independent chances each rival loses."""
    with np.errstate(divide="ignore"):
        log_cutoffs = np.log(true_weight) + log_ratios
    return -np.expm1(_log_gamma_cdfs(other_shapes, log_cutoffs).sum())


def _max_pairwise_error(true_shape, other_shapes, log_ratios):
    """Bound the top-1 error below by the largest pairwise Beta tail."""
    smaller_share = np.exp(log_expit(-np.abs(log_ratios)))
    pair_errors = np.where(
        log_ratios >= 0,
        betainc(true_shape, other_shapes, smaller_share),
        betaincc(other_shapes, true_shape, smaller_share),
    )
    return np.max(pair_errors)


def _top1_quadrature_points(true_shape, other_shapes, log_ratios, lower, upper):
    """Bracket sharp changes using the rival weight quantiles with the largest cutoffs."""
    with np.errstate(divide="ignore", over="ignore"):
        levels = np.array([1e-12, 0.5, 1 - 1e-12])[:, None]
        log_quantiles = np.log(gammaincinv(other_shapes, levels)) - log_ratios
        rivals = np.unique(log_quantiles.argmax(axis=1))
        # Keep the full bracket for each selected rival, including both tails.
        cutoffs = np.exp(log_quantiles[:, rivals].ravel())
        points = np.log(gammainc(true_shape, cutoffs)) - np.log(gammaincc(true_shape, cutoffs))
    return np.unique(points[(points > lower) & (points < upper)])


def _top1_error(true_shape, other_shapes, log_ratios):
    """Average the conditional error over the true class's Gamma weight.

    Integrate in logit-CDF coordinates and scale by the largest pairwise error
    so the quadrature resolves rare events.
    """
    max_pair_error = _max_pairwise_error(true_shape, other_shapes, log_ratios)
    if max_pair_error == 0:
        return 0.0
    log_scale = np.log(max_pair_error)

    def integrand(logit_cdf):
        if logit_cdf < 0:
            true_weight = gammaincinv(true_shape, np.exp(log_expit(logit_cdf)))
        else:
            true_weight = gammainccinv(true_shape, expit(-logit_cdf))
        error = _conditional_top1_error(true_weight, other_shapes, log_ratios)
        if error == 0:
            return 0.0
        log_density = log_expit(logit_cdf) + log_expit(-logit_cdf)
        return np.exp(log_density - log_scale + np.log(error))

    # The pairwise lower bound sets the left cutoff. On the right the
    # conditional error decreases with the true weight.
    lower = max(log_scale + np.log(1e-13), np.log(np.nextafter(0.0, 1.0)))
    upper = -np.log(1e-13)
    points = _top1_quadrature_points(true_shape, other_shapes, log_ratios, lower, upper)
    scaled_error, _ = quad(integrand, lower, upper, points=points,
                           epsabs=1e-10, epsrel=1e-10, limit=140)
    return min(scaled_error * max_pair_error, 1.0)


class UniformAverageTop1Scorer(_MulticlassScorer):
    """Top-1 error averaged over random class mixes.

    Mixes follow a Dirichlet distribution with shapes K * exponent * prior.
    The default exponent of one and a uniform prior give uniform mixes.
    Conditional on the label, its Gamma shape increases by one. Only this
    weight is integrated numerically; all competitor probabilities are exact
    Gamma CDFs. The decision ranks p_k / (reference_prior_k * cost_k)
    times the random class weight.
    """

    default_exponent = 1.0

    def _loss(self, batch, exponent):
        with np.errstate(over="ignore"):
            shapes = (len(batch.prior) * batch.prior) * exponent
        # Subnormal shapes lose precision in the Gamma CDF. Beyond 2**53 the
        # unit size-bias increment is itself below double-precision resolution.
        if np.any(shapes < np.finfo(float).tiny) or np.any(shapes >= 2**53):
            raise ValueError("exponent and prior give a Gamma shape outside numerical range")
        errors = np.empty(len(batch.labels))
        for index, (row, label) in enumerate(zip(batch.log_evidence, batch.labels)):
            competitors = np.isfinite(row)
            competitors[label] = False
            if not np.isfinite(row[label]):
                errors[index] = 1.0
            elif not np.any(competitors):
                errors[index] = 0.0
            else:
                errors[index] = _top1_error(
                    shapes[label] + 1, shapes[competitors], row[label] - row[competitors],
                )
        return _weighted_loss(errors, batch.outcome_log_weights)
