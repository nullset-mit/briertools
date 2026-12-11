"""Dirichlet-averaged top-1 error."""

import numpy as np
from scipy.integrate import quad
from scipy.special import gammainc
from scipy.stats import gamma

from ._multiclass import _MulticlassScorer, _weighted_loss


def _conditional_top1_error(true_weight, other_shapes, log_ratios):
    """A rival loses if its Gamma weight is below the true weight multiplied
    by the true-to-rival evidence ratio. Given the true weight, the rival
    weights are independent, so their CDFs multiply.
    """
    with np.errstate(over="ignore"):
        cutoffs = np.exp(np.log(true_weight) + log_ratios)
    rival_cdfs = gammainc(other_shapes, cutoffs)
    return 1 - np.prod(rival_cdfs)


def _top1_error(true_shape, other_shapes, log_ratios):
    """Average the conditional error over the true class's Gamma weight."""
    true_weight_distribution = gamma(true_shape)

    def integrand(true_weight):
        error = _conditional_top1_error(true_weight, other_shapes, log_ratios)
        return error * true_weight_distribution.pdf(true_weight)

    error, _ = quad(integrand, 0, np.inf)
    return error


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
