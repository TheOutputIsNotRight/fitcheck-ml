import numpy as np
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from fitcheck.logreg_scratch import ScratchLogisticRegression, sigmoid


def test_sigmoid_is_stable_for_large_inputs():
    z = np.array([-1000.0, 0.0, 1000.0])
    assert np.allclose(sigmoid(z), [0.0, 0.5, 1.0])


def test_matches_sklearn_coefficients():
    X, y = make_classification(n_samples=600, n_features=7, n_informative=5, random_state=0)
    X = StandardScaler().fit_transform(X)
    ours = ScratchLogisticRegression(C=1.0).fit(X, y)
    ref = LogisticRegression(C=1.0, tol=1e-10, max_iter=10_000).fit(X, y)
    assert np.allclose(ours.coef_, ref.coef_[0], atol=1e-3)
    assert np.isclose(ours.intercept_, ref.intercept_[0], atol=1e-3)
    assert np.allclose(ours.predict_proba(X)[:, 1], ref.predict_proba(X)[:, 1], atol=1e-4)


def test_loss_decreases():
    X, y = make_classification(n_samples=300, n_features=4, random_state=1)
    m = ScratchLogisticRegression(C=1.0).fit(X, y)
    assert all(a >= b - 1e-9 for a, b in zip(m.loss_history, m.loss_history[1:]))
