"""Power-family proper losses on multiclass probability forecasts."""

import numpy as np
from scipy.special import expit, logsumexp

from ._multiclass import _MulticlassScorer, _weighted_loss


def _log_complements(logits):
    """Return log(1 - p) for each class.

    Only the most likely class can have p above 1/2, so only its complement
    risks rounding to zero. For that class, sum the other probabilities in
    log space instead.
    """
    centered = logits - logits.max(axis=1, keepdims=True)
    log_p = centered - logsumexp(centered, axis=1, keepdims=True)
    with np.errstate(divide="ignore"):
        log_complement = np.log1p(-np.exp(log_p))

    data_idx = np.arange(len(log_p))
    top_idx = np.argmax(log_p, axis=1)
    log_p_no_top = log_p.copy()
    log_p_no_top[data_idx, top_idx] = -np.inf
    log_complement[data_idx, top_idx] = logsumexp(log_p_no_top, axis=1)
    return log_complement


def _rival_loss(log_complement, exponent):
    """Loss on a rival class with probability p, given complement = 1 - p.

    This is the integral of t (1 - t)^(a - 2) from 0 to p, the incomplete beta B(p; 2, a - 1).
    Writing t = 1 - (1 - t) leaves two powers of (1 - t) to integrate.
    Callers handle the logarithmic case a = 1.
    """
    loss = (
        np.expm1(exponent * log_complement) / exponent
        - np.expm1((exponent - 1) * log_complement) / (exponent - 1)
    )
    # The integral is nonnegative, but the subtraction can round below zero.
    return np.maximum(loss, 0)


class InverseTsallisScorer(_MulticlassScorer):
    """Tsallis power divergence on the complements of the class probabilities.

    The default exponent is the number of classes K. For exponent a, the
    generating function is (K-1) sum(x**a) / (a (a-1)), with the logarithmic
    limit at a=1. At the default this gives the independent-decisions loss.
    """

    def _loss(self, batch, exponent):
        log_complements = _log_complements(batch.adjusted_logits)
        data_idx = np.arange(len(batch.labels))
        log_true_complement = log_complements[data_idx, batch.labels]
        # A complement of one gives zero contribution to the false-class sum.
        log_complements[data_idx, batch.labels] = 0
        if exponent == 1:
            loss = -log_complements.sum(axis=1)
        else:
            true_class_loss = np.exp(exponent * log_true_complement) / exponent
            rival_loss = _rival_loss(log_complements, exponent).sum(axis=1)
            loss = true_class_loss + rival_loss
        n_rivals = log_complements.shape[1] - 1
        log_weight = np.log(n_rivals) + batch.outcome_log_weights
        return _weighted_loss(loss, log_weight)


class PseudosphericalScorer(_MulticlassScorer):
    """One minus the pseudospherical credit, with exponent greater than one.

    At the default exponent of two the credit is q_y / ||q||_2.
    """

    default_exponent = 2
    min_exponent = 1

    def _loss(self, batch, exponent):
        logits = batch.adjusted_logits
        centered = logits - logits.max(axis=1, keepdims=True)
        true_logit = centered[np.arange(len(batch.labels)), batch.labels]
        with np.errstate(over="ignore"):
            log_norm = np.logaddexp.reduce(exponent * centered, axis=1) / exponent
            log_credit = (exponent - 1) * (true_logit - log_norm)
        return _weighted_loss(-np.expm1(log_credit), batch.outcome_log_weights)


class PairwiseInverseTsallisScorer(_MulticlassScorer):
    """Sum the binary inverse Tsallis losses against the observed class.

    Exponent two (the default) gives the pairwise Brier loss. Exponent one
    gives the sum of the pairwise log losses. Two zero-mass classes receive
    equal conditional probability in their head-to-head comparison. Each
    competitor's loss is multiplied by its cost.
    """

    default_exponent = 2

    def _loss(self, batch, exponent):
        logits = batch.adjusted_logits
        data_idx = np.arange(len(batch.labels))
        true_logit = logits[data_idx, batch.labels, None]
        both_zero = np.isneginf(logits) & np.isneginf(true_logit)
        rival_log_odds = np.subtract(logits, true_logit, out=np.zeros_like(logits), where=~both_zero)
        if exponent == 1:
            pair_losses = np.logaddexp(0, rival_log_odds)
        elif exponent == 2:
            pair_losses = expit(rival_log_odds) ** 2
        else:
            log_rival_share = -np.logaddexp(0, -rival_log_odds)
            log_true_share = -np.logaddexp(0, rival_log_odds)
            true_loss = np.exp(exponent * log_rival_share) / exponent
            pair_losses = true_loss + _rival_loss(log_true_share, exponent)
        pair_losses[data_idx, batch.labels] = 0
        return _weighted_loss(pair_losses, batch.competitor_log_weights).sum(axis=1)


class PairwiseLogLossScorer(PairwiseInverseTsallisScorer):
    """Pairwise inverse Tsallis with exponent one (pairwise log loss) by default."""

    default_exponent = 1
