
import unittest
from dataclasses import replace

from src.contracts import CaptureState, FieldObservation, HttpRequest
from src.validation import validate_http


class TestHttpValidation(unittest.TestCase):

    def setUp(self):
        self.request = HttpRequest(
            method=FieldObservation(CaptureState.PRESENT, "GET"),
            path=FieldObservation(CaptureState.PRESENT, "/products"),
            query=FieldObservation(CaptureState.EMPTY, ""),
            body=FieldObservation(CaptureState.ABSENT, None),
        )

        self.limits = dict.fromkeys(
            ("method", "path", "query", "body"), 100
        )

    def validate(self, request):
        return validate_http(
            request,
            field_limits=self.limits,
            max_request_bytes=400,
        )

    def test_valid_request(self):
        self.assertIs(self.validate(self.request), self.request)

    def test_invalid_capture_states(self):
        cases = (
            (CaptureState.PRESENT, ""),
            (CaptureState.EMPTY, "text"),
            (CaptureState.ABSENT, ""),
            (CaptureState.NOT_CAPTURED, "text"),
            (CaptureState.REDACTED, "text"),
        )

        for state, raw in cases:
            with self.subTest(state=state):
                request = replace(
                    self.request,
                    body=FieldObservation(state, raw),
                )
                with self.assertRaises(ValueError):
                    self.validate(request)

    def test_required_field(self):
        request = replace(
            self.request,
            path=FieldObservation(CaptureState.ABSENT, None),
        )

        with self.assertRaises(ValueError):
            self.validate(request)

    def test_field_limit(self):
        self.limits["path"] = 2

        with self.assertRaises(ValueError):
            self.validate(self.request)

    def test_request_limit(self):
        with self.assertRaises(ValueError):
            validate_http(
                self.request,
                field_limits=self.limits,
                max_request_bytes=5,
            )

    def test_invalid_unicode(self):
        request = replace(
            self.request,
            body=FieldObservation(CaptureState.PRESENT, "\ud800"),
        )

        with self.assertRaises(ValueError):
            self.validate(request)


if __name__ == "__main__":
    unittest.main()
