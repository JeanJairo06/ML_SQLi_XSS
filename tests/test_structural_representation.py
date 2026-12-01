
import unittest

import numpy as np

from src.contracts import (
    CaptureState,
    FieldObservation,
    HttpRequest,
)
from src.structural_representation import (
    StructuralVectorizer,
    project_structural,
)


def make_request(method="GET", path="/example"):
    return HttpRequest(
        method=FieldObservation(
            CaptureState.PRESENT, method
        ),
        path=FieldObservation(
            CaptureState.PRESENT, path
        ),
        query=FieldObservation(
            CaptureState.EMPTY, ""
        ),
        body=FieldObservation(
            CaptureState.ABSENT, None
        ),
    )


class TestStructuralVectorizer(unittest.TestCase):

    def test_projection(self):
        numeric, method = project_structural(
            make_request(path="/alpha/beta")
        )

        self.assertEqual(
            numeric, (11, 0, None, 2)
        )

        self.assertEqual(method, "GET")

    def test_no_literal_path(self):
        first = project_structural(
            make_request(path="/alpha")
        )

        second = project_structural(
            make_request(path="/bravo")
        )

        self.assertEqual(first, second)

    def test_fit_only_and_unknown_category(self):
        vectorizer = StructuralVectorizer()

        training = vectorizer.fit_transform([
            make_request("GET", "/a"),
            make_request("POST", "/abcd"),
        ])

        self.assertEqual(
            vectorizer.selected_columns,
            ("path_length",),
        )

        self.assertEqual(training.n_features, 3)

        evaluation = vectorizer.transform([
            make_request("HEAD", "/abcdefg"),
        ])

        self.assertEqual(
            evaluation.layout_hash,
            training.layout_hash,
        )

        np.testing.assert_array_equal(
            evaluation.matrix.toarray()[0, 1:],
            [0.0, 0.0],
        )

        np.testing.assert_array_equal(
            vectorizer.medians,
            [3.5],
        )

    def test_lifecycle(self):
        vectorizer = StructuralVectorizer()

        with self.assertRaises(ValueError):
            vectorizer.transform([make_request()])

        vectorizer.fit_transform([make_request()])

        with self.assertRaises(ValueError):
            vectorizer.fit_transform([make_request()])
