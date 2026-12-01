
import unittest
from dataclasses import replace

from src.contracts import CaptureState, FieldObservation, HttpRequest
from src.representation import project_text, MAX_TEXT_LENGTH


class TestTextRepresentation(unittest.TestCase):

    def setUp(self):
        self.request = HttpRequest(
            method=FieldObservation(CaptureState.PRESENT, "GET"),
            path=FieldObservation(CaptureState.PRESENT, "/Products"),
            query=FieldObservation(CaptureState.PRESENT, "page=1"),
            body=FieldObservation(CaptureState.ABSENT, None),
        )

    def test_field_order(self):
        self.assertEqual(
            project_text(self.request),
            ("/Products", "page=1", ""),
        )

    def test_include_method(self):
        self.assertEqual(
            project_text(self.request, include_method=True),
            ("GET", "/Products", "page=1", ""),
        )

    def test_unobserved_fields(self):
        for state in (
            CaptureState.ABSENT,
            CaptureState.NOT_CAPTURED,
            CaptureState.REDACTED,
        ):
            with self.subTest(state=state):
                request = replace(
                    self.request,
                    body=FieldObservation(state, None),
                )

                self.assertEqual(project_text(request)[2], "")
                self.assertIsNone(request.body.raw)

    def test_empty_field(self):
        request = replace(
            self.request,
            body=FieldObservation(CaptureState.EMPTY, ""),
        )

        self.assertEqual(project_text(request)[2], "")

    def test_text_length(self):
        text = "a" * (MAX_TEXT_LENGTH + 100)

        request = replace(
            self.request,
            body=FieldObservation(CaptureState.PRESENT, text),
        )

        self.assertEqual(
            len(project_text(request)[2]),
            MAX_TEXT_LENGTH,
        )
        self.assertEqual(request.body.raw, text)

    def test_preserve_case(self):
        self.assertEqual(
            project_text(self.request)[0],
            "/Products",
        )
