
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
