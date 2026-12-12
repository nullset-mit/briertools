import unittest

import numpy as np
from numpy.testing import assert_allclose
from scipy.integrate import quad
from sklearn.dummy import DummyClassifier
from sklearn.model_selection import cross_val_score

from briertools import (
    ApproximateUniformAverageTop1Scorer,
    InverseTsallisScorer,
    PairwiseInverseTsallisScorer,
    PairwiseLogLossScorer,
    PseudosphericalScorer,
    UniformAverageTop1Scorer,
)


RULES = (
    InverseTsallisScorer,
    PseudosphericalScorer,
    UniformAverageTop1Scorer,
    PairwiseInverseTsallisScorer,
    PairwiseLogLossScorer,
)


def threshold_loss(probabilities, label, exponent):
    """Integrate the cost of each one-vs-rest decision over its thresholds."""
    def density(threshold):
        return (len(probabilities) - 1) * (1 - threshold) ** (exponent - 2)

    loss = 0.0
    for k, p in enumerate(probabilities):
        if k == label:
            loss += quad(lambda t: (1 - t) * density(t), p, 1)[0]
        else:
            loss += quad(lambda t: t * density(t), 0, p)[0]
    return loss


class TestMulticlassScoring(unittest.TestCase):
    def test_inverse_tsallis_thresholds(self):
        p = np.array([0.55, 0.3, 0.15])
        for exponent in (None, 0.7, 1, 1 + 1e-10, 2.3):
            with self.subTest(exponent=exponent):
                scorer = InverseTsallisScorer(exponent=exponent)
                expected = [threshold_loss(p, i, exponent or len(p)) for i in range(3)]
                assert_allclose(
                    scorer.pointwise_loss([0, 1, 2], np.tile(p, (3, 1))),
                    expected,
                    rtol=1e-8,
                )

    def test_inverse_tsallis_thresholds_near_exponent_one(self):
        p = np.array([0.55, 0.3, 0.15])
        exponent = 1 + 1e-10
        expected = [threshold_loss(p, i, exponent) for i in range(3)]
        losses = InverseTsallisScorer(exponent).pointwise_loss(range(3), np.tile(p, (3, 1)))
        assert_allclose(losses, expected, rtol=1e-8)

    def test_inverse_tsallis_confident_mistake(self):
        # The rival rounds to one, but its complement still has mass p_true.
        p_true = 1e-20
        forecast = [[p_true, 1.0]]
        # At exponent 0.7, integrate the true and rival terms separately.
        true_loss = (1 - p_true)**0.7 / 0.7
        rival_loss = (p_true**-0.3 - 1) / 0.3 - (1 - p_true**0.7) / 0.7
        fractional_loss = true_loss + rival_loss
        for exponent, expected in ((1, -np.log(p_true)), (0.7, fractional_loss)):
            with self.subTest(exponent=exponent):
                loss = InverseTsallisScorer(exponent).score([0], forecast)
                assert_allclose(loss, expected, rtol=1e-12)

    def test_inverse_tsallis_large_exponent(self):
        exponent = 1e155
        loss = InverseTsallisScorer(exponent).score([0], [[1.0, 1 / exponent]])
        # At p = 1/a, the beta upper tail (1 - p)**(a - 1) * (1 + (a - 1)*p)
        # tends to 2/e. Scale the loss to compare the lower-tail mass directly.
        assert_allclose(loss * exponent * exponent, 1 - 2 / np.e, rtol=1e-12)

    def test_spherical_and_pseudospherical(self):
        p = np.array([0.5, 0.3, 0.2])
        for exponent in (2, 3.4):
            with self.subTest(exponent=exponent):
                scorer = PseudosphericalScorer() if exponent == 2 else PseudosphericalScorer(exponent)
                expected = 1 - (p / np.linalg.norm(p, ord=exponent)) ** (exponent - 1)
                assert_allclose(scorer.pointwise_loss(range(3), np.tile(p, (3, 1))), expected)

    def test_approximate_top1_matches_uniform_forecasts(self):
        rule = ApproximateUniformAverageTop1Scorer()
        exponents = []
        for n_classes in range(2, 51):
            p = np.full((1, n_classes), 1 / n_classes)
            accuracy = 1 - rule.score([0], p)
            harmonic = sum(1 / k for k in range(1, n_classes + 1))
            self.assertAlmostEqual(accuracy, harmonic / n_classes, places=12)
            exponents.append(1 / (1 + np.log(accuracy) / np.log(n_classes)))
        self.assertAlmostEqual(exponents[0], 1.7095, places=4)
        self.assertTrue(np.all(np.diff(exponents) > 0))

    def test_approximate_top1_uses_pseudospherical_recentring(self):
        options = dict(cost=[1, 2, 3], prior=[0.2, 0.5, 0.3], reference_prior=[0.5, 0.3, 0.2])
        p = np.array([[0.5, 0.2, 0.3], [0.1, 0.7, 0.2]])
        exponent = np.log(3) / np.log(1 + 1 / 2 + 1 / 3)
        expected = PseudosphericalScorer(exponent, **options).pointwise_loss([0, 1], p)
        actual = ApproximateUniformAverageTop1Scorer(**options).pointwise_loss([0, 1], p)
        assert_allclose(actual, expected)

    def test_pairwise_formulas(self):
        p = np.array([0.5, 0.3, 0.2])
        for y in range(3):
            others = np.delete(p, y)
            pairwise_p_true = p[y] / (p[y] + others)
            with self.subTest(y=y):
                self.assertAlmostEqual(
                    PairwiseInverseTsallisScorer().score([y], [p]), sum((1 - pairwise_p_true) ** 2)
                )
                for scorer in (PairwiseInverseTsallisScorer(1), PairwiseLogLossScorer()):
                    self.assertAlmostEqual(scorer.score([y], [p]), sum(-np.log(pairwise_p_true)))
                expected = sum(
                    threshold_loss([p_true, 1 - p_true], 0, 1.7) for p_true in pairwise_p_true
                )
                for rule in (PairwiseInverseTsallisScorer, PairwiseLogLossScorer):
                    self.assertAlmostEqual(rule(1.7).score([y], [p]), expected)

    def test_uniform_top1_inclusion_exclusion(self):
        p = np.array([0.77, 0.2, 0.03])
        scorer = UniformAverageTop1Scorer()
        for y in range(3):
            r, s = p[y] / np.delete(p, y)
            expected = (1 + r) ** -2 + (1 + s) ** -2 - (1 + r + s) ** -2
            self.assertAlmostEqual(scorer.score([y], [p]), expected, places=8)
        for k in (2, 3, 7):
            expected = 1 - sum(1 / i for i in range(1, k + 1)) / k
            self.assertAlmostEqual(scorer.score([0], [np.full(k, 1 / k)]), expected, places=8)

    def test_top1_resolves_rare_errors(self):
        p = np.array([1 - 1e-8, 7e-9, 3e-9])
        r, s = p[0] / p[1:]
        expected = (1 + r) ** -2 + (1 + s) ** -2 - (1 + r + s) ** -2
        assert_allclose(UniformAverageTop1Scorer().score([0], [p]), expected, rtol=1e-8, atol=0)

    def test_top1_resolves_concentrated_competitor(self):
        shapes = np.array([0.1, 1e-4, 5e5])
        prior = shapes / shapes.sum()
        p = np.array([1, 1e4, 5e-7])
        scorer = UniformAverageTop1Scorer(exponent=shapes.sum() / 3, prior=prior)

        # Direct integration against the Gamma(1.1) density, splitting at
        # t=0.24, 0.25, 0.26 and 1, of 1 - P(1e-4, 1e-4*t) * P(5e5, 2e6*t).
        conditional_error = 0.18360807025362555
        expected = conditional_error * (prior[0] / (1 / 3))
        assert_allclose(scorer.score([0], [p / p.sum()]), expected, rtol=1e-9, atol=0)

    def test_top1_alternate_prior_and_cost(self):
        # Gamma competitor shapes 1 and 2 have elementary CDFs. The size-biased
        # true-class weight has shape 4, with Laplace transform (1 + r)^-4.
        prior = np.array([1, 2, 3]) / 6
        reference = np.array([0.4, 0.4, 0.2])
        cost = np.array([0.6, 2, 1.5])
        p = np.array([0.3, 0.2, 0.5])
        evidence = p / (reference * cost)
        r, s = evidence[2] / evidence[:2]
        single_r = (1 + r) ** -4
        single_s = (1 + s) ** -4 + 4 * s / (1 + s) ** 5
        joint = (1 + r + s) ** -4 + 4 * s / (1 + r + s) ** 5
        expected = (single_r + single_s - joint) * prior[2] / (reference[2] * cost[2])
        scorer = UniformAverageTop1Scorer(2, cost=cost, prior=prior, reference_prior=reference)
        self.assertAlmostEqual(scorer.score([2], [p]), expected, places=8)

    def test_recentered_losses(self):
        p = np.array([0.4, 0.35, 0.25])
        prior = np.array([0.7, 0.2, 0.1])
        reference = np.array([0.2, 0.4, 0.4])
        cost = np.array([2.5, 0.8, 1.5])
        options = dict(prior=prior, reference_prior=reference, cost=cost)
        weights = prior / reference
        recentered_p = p * weights / cost
        recentered_p /= recentered_p.sum()
        for y in range(3):
            for rule in (InverseTsallisScorer, PseudosphericalScorer):
                with self.subTest(y=y, rule=rule):
                    expected = weights[y] / cost[y] * rule().score([y], [recentered_p])
                    self.assertAlmostEqual(rule(**options).score([y], [p]), expected)
            for rule in (PairwiseInverseTsallisScorer, PairwiseLogLossScorer):
                with self.subTest(y=y, rule=rule):
                    wrong = np.arange(3) != y
                    pairwise_p_true = recentered_p[y] / (recentered_p[y] + recentered_p[wrong])
                    terms = ((1 - pairwise_p_true) ** 2 if rule == PairwiseInverseTsallisScorer
                             else -np.log(pairwise_p_true))
                    expected = weights[y] * np.dot(cost[wrong], terms)
                    self.assertAlmostEqual(rule(**options).score([y], [p]), expected)

    def test_expected_loss_minimized_at_truth(self):
        truth = np.array([0.22, 0.31, 0.47])
        options = dict(cost=[1.7, 0.9, 2.1], prior=[0.35, 0.5, 0.15],
                       reference_prior=[0.2, 0.37, 0.43])
        def risk(scorer, report):
            return truth @ scorer.pointwise_loss(range(3), np.tile(report, (3, 1)))

        for rule in RULES:
            for exponent in (None, 1.5):
                with self.subTest(rule=rule, exponent=exponent):
                    scorer = rule(exponent=exponent, **options)
                    baseline = risk(scorer, truth)
                    for change in (np.array([0.02, -0.02, 0]), np.array([-0.015, 0, 0.015])):
                        self.assertGreater(risk(scorer, truth + change), baseline)
                        self.assertGreater(risk(scorer, truth - change), baseline)

    def test_simplex_boundary_and_binary_input(self):
        for rule in RULES:
            with self.subTest(rule=rule):
                scorer = rule()
                assert_allclose(scorer.pointwise_loss([0, 1, 2], np.eye(3)), 0, atol=1e-13)
                p = np.array([0.1, 0.3, 0.8])
                y = [0, 1, 1]
                binary = scorer.pointwise_loss(y, p)
                assert_allclose(binary, scorer.pointwise_loss(y, np.column_stack([1 - p, p])))
                self.assertAlmostEqual(scorer.score(y, p), binary.mean())
        self.assertTrue(np.isposinf(PairwiseLogLossScorer().score([0], [[0, 0.4, 0.6]])))
        self.assertAlmostEqual(UniformAverageTop1Scorer().score([0], [[0, 0.4, 0.6]]), 1)

    def test_pairwise_zero_mass_ties_and_subnormal_reports(self):
        # The zero-mass pair splits equally, and the remaining rival always wins.
        self.assertAlmostEqual(PairwiseInverseTsallisScorer().score([0], [[0, 0, 1]]), 1.25)
        smallest = np.nextafter(0.0, 1.0)
        self.assertAlmostEqual(
            PairwiseLogLossScorer().score([0], [[smallest, 1]]), -np.log(smallest)
        )

    def test_perfect_report_under_extreme_recentering(self):
        options = dict(prior=[0.5, 0.5], reference_prior=[1e-310, 1], cost=[1e-200, 3])
        for rule in RULES:
            with self.subTest(rule=rule):
                self.assertEqual(rule(**options).score([0], [[1, 0]]), 0)

    def test_finite_mean_of_large_recentered_losses(self):
        rule = PseudosphericalScorer(cost=[1e-308, 1])
        assert_allclose(rule.score([0, 0], [[0, 1], [0, 1]]), 1e308)

    def test_invalid_inputs(self):
        scorer = InverseTsallisScorer()
        for y, p in (
            ([0], [[0.2, 0.2]]),
            ([0], [[-0.1, 1.1]]),
            ([0], [[np.nan, 0.3]]),
            ([2], [[0.4, 0.6]]),
            ([0.5], [[0.5, 0.5]]),
            ([0, 1], [[0.1, 0.9]]),
        ):
            with self.subTest(y=y, p=p), self.assertRaises(ValueError):
                scorer.score(y, p)
        for rule in RULES:
            for options in (
                dict(exponent=0), dict(exponent=np.inf), dict(cost=[1, 0]),
                dict(prior=[1, 0]), dict(prior=[0.4, 0.4]),
                dict(reference_prior=[0.7, np.nan]), dict(cost=[1, 2, 3]),
            ):
                with self.subTest(rule=rule, options=options), self.assertRaises(ValueError):
                    rule(**options).score([0], [[0.4, 0.6]])
        with self.assertRaises(ValueError):
            PseudosphericalScorer(1).score([0], [[0.4, 0.6]])
        for exponent in (1e-310, 1e50):
            with self.subTest(exponent=exponent), self.assertRaisesRegex(ValueError, "Gamma shape"):
                UniformAverageTop1Scorer(exponent).score([0], [[0.4, 0.6]])

    def test_sklearn_uses_probability_columns_and_negative_loss(self):
        x = np.arange(12).reshape(-1, 1)
        y = np.tile(["slate", "amber", "pearl"], 4)
        for rule in RULES:
            with self.subTest(rule=rule):
                scorer = rule(prior=[0.2, 0.3, 0.5])
                estimator = DummyClassifier(strategy="prior").fit(x, y)
                p = estimator.predict_proba(x[:1])
                expected = scorer.score([2], p)
                self.assertAlmostEqual(scorer.scorer(estimator, x[:1], ["slate"]), -expected)
                expected = scorer.score(range(3), np.tile([1 / 3] * 3, (3, 1)))
                folds = cross_val_score(estimator, x, y, scoring=scorer.scorer, cv=2)
                assert_allclose(folds, -expected)
