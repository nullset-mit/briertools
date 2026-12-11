"""Common input and aggregation conventions for multiclass probability losses."""

from dataclasses import dataclass
from numbers import Real

import numpy as np


def _class_vector(name, values):
    if values is None:
        return None
    vector = np.array(values, dtype=float, copy=True)
    if vector.ndim != 1 or vector.size < 2:
        raise ValueError(f"{name} must be a vector with one entry per class")
    if not np.all(np.isfinite(vector) & (vector > 0)):
        raise ValueError(f"{name} must have finite, strictly positive entries")
    if name != "cost":
        if not np.isclose(vector.sum(), 1, rtol=1e-6, atol=0):
            raise ValueError(f"{name} must sum to one")
        vector /= vector.sum()
    return vector


def _weighted_loss(loss, log_weight):
    """Apply positive class weights without overflowing an intermediate ratio."""
    if np.all(log_weight == 0):
        return loss
    with np.errstate(divide="ignore", over="ignore"):
        return np.exp(np.log(loss) + log_weight)


def _mean_loss(losses):
    """Scale large losses when their sum could overflow before averaging."""
    largest = losses.max()
    if np.isfinite(largest) and largest > np.finfo(float).max / losses.size:
        return float((losses / largest).mean() * largest)
    return float(losses.mean())


def _validate_forecasts(y_true, y_pred):
    """Return integer class indices and a two-dimensional probability matrix."""
    p = np.asarray(y_pred, dtype=float)
    if p.ndim == 1:
        p = np.column_stack((1 - p, p))
    if p.ndim != 2 or p.shape[1] < 2 or p.shape[0] == 0:
        raise ValueError("y_pred must contain probability rows for at least two classes")
    if not np.all(np.isfinite(p) & (p >= 0) & (p <= 1)):
        raise ValueError("probabilities must be finite and between zero and one")
    if not np.allclose(p.sum(axis=1), 1, rtol=1e-6, atol=0):
        raise ValueError("each row of probabilities must sum to one")

    y = np.asarray(y_true)
    if (
        y.shape != (p.shape[0],)
        or y.dtype.kind not in "iub"
        or np.any(y < 0)
        or np.any(y >= p.shape[1])
    ):
        raise ValueError("y_true must contain one integer class index per probability row")
    return y.astype(np.intp, copy=False), p


@dataclass(frozen=True)
class _ForecastBatch:
    """Let d be the target-to-reference prior ratio and c the class cost.

    An observed-class loss gets weight d[y] / c[y], and a pairwise loss
    against class j gets d[y] * c[j].
    """

    labels: np.ndarray
    log_prob: np.ndarray
    prior: np.ndarray
    log_reference_prior: np.ndarray
    log_cost: np.ndarray

    @property
    def _log_prior_ratio(self):
        return np.log(self.prior) - self.log_reference_prior

    @property
    def adjusted_logits(self):
        return self.log_prob + (self._log_prior_ratio - self.log_cost)

    @property
    def log_evidence(self):
        """Top-1 draws the target mix separately via the Gamma weights."""
        return self.log_prob - (self.log_reference_prior + self.log_cost)

    @property
    def outcome_log_weights(self):
        return (self._log_prior_ratio - self.log_cost)[self.labels]

    @property
    def competitor_log_weights(self):
        return self._log_prior_ratio[self.labels, None] + self.log_cost


class _MulticlassScorer:
    """A mean loss on class probabilities, with optional class costs and priors.

    `exponent` selects the sharpness of the scoring rule. `cost`, `prior`
    (target class mix), and `reference_prior` (class mix for the reported
    probabilities) are positive vectors in probability-column order.
    Each prior defaults to uniform and must sum to one. Costs default to one.
    """

    default_exponent = None  # Use the number of classes.
    min_exponent = 0

    def __init__(self, exponent=None, *, cost=None, prior=None, reference_prior=None):
        if exponent is None:
            exponent = self.default_exponent
        if exponent is not None:
            if (
                isinstance(exponent, bool)
                or not isinstance(exponent, Real)
                or not np.isfinite(exponent)
                or exponent <= self.min_exponent
            ):
                raise ValueError(f"exponent must be finite and greater than {self.min_exponent}")
            exponent = float(exponent)
        self.exponent = exponent
        self.cost = _class_vector("cost", cost)
        self.prior = _class_vector("prior", prior)
        self.reference_prior = _class_vector("reference_prior", reference_prior)

    def pointwise_loss(self, y_true, y_pred):
        """Return one loss per row, including any cost and prior weighting.

        Labels are zero-based probability-column indices. Predictions have shape
        (n_samples, n_classes), or (n_samples,) for binary class-1 probabilities.
        """
        y, p = _validate_forecasts(y_true, y_pred)
        n_classes = p.shape[1]
        for name in ("cost", "prior", "reference_prior"):
            value = getattr(self, name)
            if value is not None and value.size != n_classes:
                raise ValueError(f"{name} must have one entry per probability column")
        uniform = np.full(n_classes, 1 / n_classes)
        prior = uniform if self.prior is None else self.prior
        reference_prior = uniform if self.reference_prior is None else self.reference_prior
        cost = np.ones(n_classes) if self.cost is None else self.cost
        exponent = n_classes if self.exponent is None else self.exponent
        with np.errstate(divide="ignore"):
            batch = _ForecastBatch(
                labels=y,
                log_prob=np.log(p),
                prior=prior,
                log_reference_prior=np.log(reference_prior),
                log_cost=np.log(cost),
            )
        return self._loss(batch, exponent)

    def score(self, y_true, y_pred):
        """Return mean pointwise loss. Lower values are better."""
        return _mean_loss(self.pointwise_loss(y_true, y_pred))

    def scorer(self, estimator, X, y_true):
        """Scikit-learn scoring callable. Higher values (lower loss) are better."""
        probabilities = estimator.predict_proba(X)
        classes = np.asarray(estimator.classes_)
        if np.shape(probabilities) != (len(y_true), len(classes)):
            raise ValueError("predict_proba must return one column per estimator class")
        indices = {label: i for i, label in enumerate(classes)}
        try:
            y = [indices[label] for label in y_true]
        except KeyError as exc:
            raise ValueError(f"label {exc} is absent from estimator.classes_") from exc
        return -self.score(y, probabilities)
