import unittest

import numpy as np
from sklearn.datasets import make_classification

from src.modeling import make_models


class GradeModelTest(unittest.TestCase):
    def test_lasso_predictions_are_independent_of_global_random_state(self):
        features, labels = make_classification(
            n_samples=90, n_features=30, n_informative=6, n_redundant=12, random_state=0,
        )
        self.addCleanup(np.random.set_state, np.random.get_state())
        predictions = []
        for seed in (11, 76):
            np.random.seed(seed)
            model = make_models()["LASSO logistic regression"]
            model.fit(features[:75], labels[:75])
            predictions.append(model.predict_proba(features[75:])[:, 1])

        np.testing.assert_array_equal(predictions[0], predictions[1])
