"""Power-family proper losses on multiclass probability forecasts."""

import numpy as np

from ._multiclass import _MulticlassScorer


def _rival_loss(complement, exponent):
    """Loss on a rival class with probability p, given complement = 1 - p.

    This is the integral of t (1 - t)^(a - 2) from 0 to p, the incomplete beta B(p; 2, a - 1).
    Writing t = 1 - (1 - t) leaves two powers of (1 - t) to integrate.
    Callers handle the logarithmic case a = 1.
    """
    with np.errstate(divide="ignore"):
        return (
            (1 - complement ** (exponent - 1)) / (exponent - 1)
            - (1 - complement**exponent) / exponent
        )

class InverseTsallisScorer(_MulticlassScorer):
    """Tsallis power divergence on the complements of the class probabilities.

    The default exponent is the number of classes K. For exponent a, the
    generating function is (K-1) sum(x**a) / (a (a-1)), with the logarithmic
    limit at a=1. At the default this gives the independent-decisions loss.
    """

    def _loss(self, batch, exponent):
        probabilities = batch.adjusted_probabilities
        complements = 1 - probabilities
        data_idx = np.arange(len(batch.labels))
        true_complement = complements[data_idx, batch.labels]
        # A complement of one gives zero contribution to the false-class sum.
        complements[data_idx, batch.labels] = 1
        if exponent == 1:
            with np.errstate(divide="ignore"):
                loss = -np.log(complements).sum(axis=1)
        else:
            true_class_loss = true_complement**exponent / exponent
            rival_loss = _rival_loss(complements, exponent).sum(axis=1)
            loss = true_class_loss + rival_loss
        n_rivals = probabilities.shape[1] - 1
        return (n_rivals) * loss * batch.outcome_weights


class PseudosphericalScorer(_MulticlassScorer):
    """One minus the pseudospherical credit, with exponent greater than one.

    At the default exponent of two the credit is q_y / ||q||_2.
    """

    default_exponent = 2
    min_exponent = 1

    def _loss(self, batch, exponent):
        probabilities = batch.adjusted_probabilities
        true_probability = probabilities[np.arange(len(batch.labels)), batch.labels]
        norm = np.linalg.norm(probabilities, ord=exponent, axis=1)
        loss = 1 - (true_probability / norm) ** (exponent - 1)
        return loss * batch.outcome_weights


class PairwiseInverseTsallisScorer(_MulticlassScorer):
    """Sum the binary inverse Tsallis losses against the observed class.

    Exponent two (the default) gives the pairwise Brier loss. Exponent one
    gives the sum of the pairwise log losses. Two zero-mass classes receive
    equal conditional probability in their head-to-head comparison. Each
    competitor's loss is multiplied by its cost.
    """

    default_exponent = 2

    def _loss(self, batch, exponent):
        mass = batch.adjusted_mass
        data_idx = np.arange(len(batch.labels))
        true_mass = mass[data_idx, batch.labels, None]
        # true_mass + false_mass
        pair_mass = true_mass + mass
        true_share = np.divide(true_mass, pair_mass, out=np.full_like(mass, 0.5), where=pair_mass != 0)
        rival_share = 1 - true_share
        if exponent == 1:
            with np.errstate(divide="ignore"):
                pair_losses = -np.log(true_share)
        elif exponent == 2:
            pair_losses = (rival_share) ** 2
        else:
            # true share is complement to rival_share
            pair_losses = (rival_share)**exponent / exponent + _rival_loss(true_share, exponent)
        pair_losses[data_idx, batch.labels] = 0
        return (pair_losses * batch.competitor_weights).sum(axis=1)


class PairwiseLogLossScorer(PairwiseInverseTsallisScorer):
    """Pairwise inverse Tsallis with exponent one (pairwise log loss) by default."""

    default_exponent = 1
