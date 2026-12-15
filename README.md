# briertools

Scoring rules for probabilistic classifiers. For binary Brier, log-loss, and
decision-curve examples, see the [demos](demo/).

Source, issues and demos: <https://github.com/nullset-mit/briertools>.

## The idea

A forecast is good if it leads to good decisions. Each multiclass scorer here imagines a decision someone could make with the forecast and reports its average cost, so **lower is better**.
All of them are *strictly proper*: you get the lowest expected loss by reporting the probabilities you actually believe.

The scorers differ in the decision they imagine:

| Scorer | Imagined decision | Default exponent |
| --- | --- | --- |
| `InverseTsallisScorer` | A separate yes/no call on every class, averaged over decision thresholds | K, the number of classes |
| `PairwiseInverseTsallisScorer` | A head-to-head call between the true class and each competitor | 2 (pairwise Brier) |
| `PairwiseLogLossScorer` | The same head-to-head calls | 1 (pairwise log loss) |
| `UniformAverageTop1Scorer` | A single top guess, averaged over random class mixes | 1 |
| `ApproximateUniformAverageTop1Scorer` | A pseudospherical approximation to uniform-mix top-1 error | Set from the number of classes |
| `PseudosphericalScorer` | None: the classic spherical score, kept for comparison | 2 |

The exponent changes how the average is weighted. Start with the defaults.

## Using a scorer

```python
from briertools import PairwiseInverseTsallisScorer

p = [[0.50, 0.30, 0.20]]  # one probability row per example
y = [1]                    # zero-based column of the observed class
rule = PairwiseInverseTsallisScorer()
rule.pointwise_loss(y, p)  # one loss per example: array([0.550625])
rule.score(y, p)           # their mean: 0.550625
```

For binary problems, `p` can be a 1-D array of probabilities for class 1.

For scikit-learn model selection, pass `scoring=rule.scorer` to
`cross_val_score` or `GridSearchCV`. It calls `predict_proba`, matches labels
to `estimator.classes_`, and returns the negative mean loss, since
scikit-learn maximizes scores.

## When deployment differs from the forecasts

Three optional settings, one entry per class in column order:

- `reference_prior`: the class balance the forecasts were made under (default uniform)
- `prior`: the class balance you want to evaluate under (default uniform)
- `cost`: the cost of checking each class (default 1, must be positive)

The scorer adjusts the forecast to the new balance and costs, and weights each
loss to match, so the rule stays proper.

```python
rule = PairwiseInverseTsallisScorer(prior=[0.2, 0.5, 0.3], cost=[1, 3, 2])
```
