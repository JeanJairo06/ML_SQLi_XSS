
import unittest
from dataclasses import replace

from src.contracts import (
    CaptureState,
    FieldObservation,
    HttpRequest,
)
from src.manual_representation import (
    manual_columns,
    project_manual,
)
import numpy as np

from unittest.mock import patch
from src.manual_representation import ManualVectorizer

class TestManualRepresentation(unittest.TestCase):

    def setUp(self):
        self.request = HttpRequest(
            method=FieldObservation(
                CaptureState.PRESENT, "GET"
            ),
            path=FieldObservation(
                CaptureState.PRESENT, "/example"
            ),
            query=FieldObservation(
                CaptureState.EMPTY, ""
            ),
            body=FieldObservation(
                CaptureState.ABSENT, None
            ),
        )

    def test_representation_dimensions(self):
        expected = {
            "R1-A": 30,
            "R1-B": 21,
            "R1-C": 27,
            "R1-D": 20,
        }

        for representation, size in expected.items():
            with self.subTest(
                representation=representation
            ):
                columns = manual_columns(representation)

                values = project_manual(
                    self.request,
                    representation_id=representation,
                )

                self.assertEqual(len(columns), size)
                self.assertEqual(len(set(columns)), size)
                self.assertEqual(len(values), size)

    def test_missing_values_preserved(self):
        columns = manual_columns("R1-A")

        values = project_manual(
            self.request,
            representation_id="R1-A",
        )

        for (_, field), value in zip(columns, values):
            if field == "body":
                self.assertIsNone(value)
            else:
                self.assertIsInstance(value, float)

    def test_reduced_representation(self):
        full = dict(zip(
            manual_columns("R1-A"),
            project_manual(
                self.request,
                representation_id="R1-A",
            ),
        ))

        reduced = project_manual(
            self.request,
            representation_id="R1-C",
        )

        expected = tuple(
            full[column]
            for column in manual_columns("R1-C")
        )

        self.assertEqual(reduced, expected)

    def test_path_exclusion(self):
        modified = replace(
            self.request,
            path=FieldObservation(
                CaptureState.PRESENT, "/another-page"
            ),
        )

        original = project_manual(
            self.request,
            representation_id="R1-D",
        )

        alternative = project_manual(
            modified,
            representation_id="R1-D",
        )

        self.assertEqual(original, alternative)

    def test_invalid_representation(self):
        with self.assertRaises(ValueError):
            project_manual(
                self.request,
                representation_id="unknown",
            )



class TestManualVectorizer(unittest.TestCase):

    def setUp(self):
        self.vectorizer = ManualVectorizer(
            representation_id="R1-A"
        )

        self.rows = [
            self.make_row(1, 7),
            self.make_row(3, 7),
            self.make_row(None, None),
            self.make_row(5, 7),
        ]

    @staticmethod
    def make_row(first, second=None, third=None):
        return (
            first, second, third,
            *([None] * 27),
        )

    def fit(self, rows):
        with patch(
            "src.manual_representation.project_manual",
            side_effect=rows,
        ):
            return self.vectorizer.fit_transform(
                [None] * len(rows)
            )

    def transform(self, rows):
        with patch(
            "src.manual_representation.project_manual",
            side_effect=rows,
        ):
            return self.vectorizer.transform(
                [None] * len(rows)
            )

    def test_selection_and_imputation(self):
        batch = self.fit(self.rows)

        self.assertEqual(batch.matrix.shape, (4, 1))
        self.assertEqual(batch.matrix.dtype, np.float32)

        self.assertEqual(
            self.vectorizer.selected_indices,
            (0,),
        )

        np.testing.assert_array_equal(
            self.vectorizer.medians,
            [3.0],
        )

        np.testing.assert_allclose(
            batch.matrix.toarray().ravel(),
            [-np.sqrt(2), 0, 0, np.sqrt(2)],
            atol=1e-6,
        )

    def test_evaluation_does_not_change_fit(self):
        training = self.fit(self.rows)

        evaluation = self.transform([
            self.make_row(101, 999, 500),
        ])

        self.assertEqual(
            evaluation.layout_hash,
            training.layout_hash,
        )

        self.assertEqual(evaluation.n_features, 1)

        np.testing.assert_allclose(
            evaluation.matrix.toarray(),
            [[98 / np.sqrt(2)]],
            atol=1e-5,
        )

        np.testing.assert_array_equal(
            self.vectorizer.medians,
            [3.0],
        )

    def test_all_missing_evaluation(self):
        self.fit(self.rows)

        batch = self.transform([
            (None,) * 30,
        ])

        self.assertEqual(batch.n_rows, 1)
        self.assertEqual(batch.matrix.nnz, 0)

    def test_empty_manual_representation(self):
        rows = [
            self.make_row(7, None),
            self.make_row(7, None),
        ]

        with self.assertRaisesRegex(
            ValueError, "Empty manual representation"
        ):
            self.fit(rows)

    def test_fitting_lifecycle(self):
        with self.assertRaises(ValueError):
            self.transform(self.rows)

        self.fit(self.rows)

        with self.assertRaises(ValueError):
            self.fit(self.rows)

    def test_different_fitted_state(self):
        original = self.fit(self.rows)

        self.vectorizer = ManualVectorizer()

        alternative = self.fit([
            self.make_row(2, 7),
            self.make_row(4, 7),
            self.make_row(None, None),
            self.make_row(6, 7),
        ])

        self.assertEqual(
            original.n_features,
            alternative.n_features,
        )

        self.assertNotEqual(
            original.layout_hash,
            alternative.layout_hash,
        )
