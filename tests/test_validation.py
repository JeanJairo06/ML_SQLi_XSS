
import unittest
from dataclasses import replace

from src.contracts import CaptureState, FieldObservation, HttpRequest
from src.validation import validate_http
from src.validation import (
    validate_http,
    parse_http_envelope,
    parse_http_json,
)
import json
from pathlib import Path

from jsonschema import Draft202012Validator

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


    @classmethod
    def setUpClass(cls):
        path = (
            Path(__file__).resolve().parents[1]
            / "configs"
            / "http.schema.json"
        )

        schema = json.loads(path.read_text(encoding="utf-8"))

        Draft202012Validator.check_schema(schema)
        cls.schema_validator = Draft202012Validator(schema)

    def assert_equivalent(self, payload):
        schema_valid = self.schema_validator.is_valid(payload)

        try:
            self.parse(payload)
            python_valid = True
        except ValueError:
            python_valid = False

        self.assertEqual(schema_valid, python_valid)

    def test_schema_valid_envelope(self):
        self.assertTrue(
            self.schema_validator.is_valid(self.envelope())
        )
        self.assert_equivalent(self.envelope())

    def test_schema_capture_equivalence(self):
        states = (*CaptureState, "unknown")
        values = (None, "", "text", 123, True)

        for name in ("method", "path", "query", "body"):
            for state in states:
                for raw in values:
                    with self.subTest(field=name, state=state, raw=raw):
                        payload = self.envelope()

                        payload["predictors"][name] = {
                            "state": str(state),
                            "raw": raw,
                        }

                        self.assert_equivalent(payload)

    def test_schema_structure_equivalence(self):
        payload = self.envelope()

        cases = (
            None,
            [],
            {},
            payload | {"target": "benign"},
            payload | {"contract_version": "unknown"},
            payload | {"predictors": []},
            payload | {"predictors": {}},
        )

        for case in cases:
            with self.subTest(case=case):
                self.assert_equivalent(case)

    def test_runtime_limits_outside_schema(self):
        payload = self.envelope()
        self.limits["path"] = 2

        self.assertTrue(
            self.schema_validator.is_valid(payload)
        )

        with self.assertRaises(ValueError):
            self.parse(payload)


    def parse_message(self, content, limit=4096):
        return parse_http_json(
            content,
            max_message_bytes=limit,
            field_limits=self.limits,
            max_request_bytes=400,
        )

    def test_valid_json_message(self):
        content = json.dumps(self.envelope()).encode("utf-8")

        self.assertEqual(
            self.parse_message(content),
            self.request,
        )

    def test_invalid_json_message(self):
        cases = (
            b'{"predictors":',
            b"\xff",
            b'{"value": NaN}',
            b'{"value": 1, "value": 2}',
        )

        for content in cases:
            with self.subTest(content=content):
                with self.assertRaises(ValueError):
                    self.parse_message(content)

    def test_json_message_limit(self):
        content = json.dumps(self.envelope()).encode("utf-8")

        with self.assertRaises(ValueError):
            self.parse_message(content, limit=10)

    def test_invalid_message_limit(self):
        content = json.dumps(self.envelope()).encode("utf-8")

        for limit in (0, -1, True, None):
            with self.subTest(limit=limit):
                with self.assertRaises(ValueError):
                    self.parse_message(content, limit=limit)

    def test_json_message_semantics(self):
        payload = self.envelope()
        payload["predictors"]["body"]["state"] = "present"

        content = json.dumps(payload).encode("utf-8")

        with self.assertRaises(ValueError):
            self.parse_message(content)

    def test_json_message_field_limit(self):
        content = json.dumps(self.envelope()).encode("utf-8")
        self.limits["path"] = 2

        with self.assertRaises(ValueError):
            self.parse_message(content)


if __name__ == "__main__":
    unittest.main()
