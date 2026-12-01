
import unittest
from dataclasses import replace

from src.contracts import CaptureState, FieldObservation, HttpRequest
from src.validation import validate_http
from src.validation import validate_http, parse_http_envelope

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

    
    def envelope(self):
        return {
            "contract_version": "oe4.http.v1",
            "predictors": {
                name: {
                    "state": getattr(self.request, name).state.value,
                    "raw": getattr(self.request, name).raw,
                }
                for name in ("method", "path", "query", "body")
            },
        }

    def parse(self, payload):
        return parse_http_envelope(
            payload,
            field_limits=self.limits,
            max_request_bytes=400,
        )

    def test_valid_envelope(self):
        self.assertEqual(
            self.parse(self.envelope()),
            self.request,
        )

    def test_invalid_version(self):
        payload = self.envelope()
        payload["contract_version"] = "unknown"

        with self.assertRaises(ValueError):
            self.parse(payload)

    def test_extra_envelope_field(self):
        payload = self.envelope()
        payload["target"] = "benign"

        with self.assertRaises(ValueError):
            self.parse(payload)

    def test_missing_predictor(self):
        payload = self.envelope()
        del payload["predictors"]["path"]

        with self.assertRaises(ValueError):
            self.parse(payload)

    def test_invalid_observation(self):
        payload = self.envelope()
        payload["predictors"]["body"] = {"state": "absent"}

        with self.assertRaises(ValueError):
            self.parse(payload)

    def test_invalid_envelope_capture(self):
        payload = self.envelope()
        payload["predictors"]["body"]["state"] = "present"

        with self.assertRaises(ValueError):
            self.parse(payload)

    def test_envelope_byte_limit(self):
        self.limits["path"] = 2

        with self.assertRaises(ValueError):
            self.parse(self.envelope())



if __name__ == "__main__":
    unittest.main()
