
import unittest
from dataclasses import replace

from src.contracts import CaptureState, FieldObservation, HttpRequest
from src.representation import project_text, MAX_TEXT_LENGTH, RepresentationBatch
import numpy as np
from scipy.sparse import isspmatrix_csr, csr_matrix

from src.representation import TextVectorizer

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


    def test_sparse_representation(self):
        vectorizer = TextVectorizer()
        matrix = vectorizer.fit_transform([self.request] * 5).matrix

        self.assertTrue(isspmatrix_csr(matrix))
        self.assertEqual(matrix.dtype, np.float32)
        self.assertEqual(matrix.shape[0], 5)
        self.assertGreater(matrix.shape[1], 0)

    def test_global_normalization(self):
        vectorizer = TextVectorizer()
        matrix = vectorizer.fit_transform([self.request] * 5).matrix

        norms = np.sqrt(
            np.asarray(matrix.multiply(matrix).sum(axis=1))
        )

        np.testing.assert_allclose(
            norms, 1.0, atol=1e-6
        )

    def test_transform_consistency(self):
        vectorizer = TextVectorizer()
        training = vectorizer.fit_transform([self.request] * 5).matrix
        inference = vectorizer.transform([self.request]).matrix

        np.testing.assert_allclose(
            training[0].toarray(),
            inference.toarray(),
        )

    def test_empty_field_vocabulary(self):
        vectorizer = TextVectorizer()
        vectorizer.fit_transform([self.request] * 5)

        self.assertIsNone(vectorizer.vectorizers["body"])

    def test_separate_field_vectorizers(self):
        vectorizer = TextVectorizer()
        vectorizer.fit_transform([self.request] * 5)

        self.assertEqual(
            tuple(vectorizer.vectorizers),
            ("path", "query", "body"),
        )

    def test_transform_before_fit(self):
        vectorizer = TextVectorizer()

        with self.assertRaises(ValueError):
            vectorizer.transform([self.request])

    def test_prevent_refitting(self):
        vectorizer = TextVectorizer()
        vectorizer.fit_transform([self.request] * 5)

        with self.assertRaises(ValueError):
            vectorizer.fit_transform([self.request] * 5)

    def test_full_representation(self):
        vectorizer = TextVectorizer(
            include_method=True,
            ngram_range=(3, 5),
        )

        matrix = vectorizer.fit_transform([self.request] * 5).matrix

        self.assertEqual(matrix.shape[0], 5)
        self.assertIn("method", vectorizer.vectorizers)
    
    def test_batch_dimensions(self):
        vectorizer = TextVectorizer()
        batch = vectorizer.fit_transform([self.request] * 5)

        self.assertIsInstance(batch, RepresentationBatch)
        self.assertEqual(batch.n_rows, 5)
        self.assertEqual(batch.n_features, batch.matrix.shape[1])
        self.assertEqual(batch.representation_id, "TXT-v1")
        self.assertEqual(len(batch.layout_hash), 64)

    def test_layout_consistency(self):
        vectorizer = TextVectorizer()

        training = vectorizer.fit_transform([self.request] * 5)
        inference = vectorizer.transform([self.request])

        self.assertEqual(training.layout_hash, inference.layout_hash)
        self.assertEqual(training.n_features, inference.n_features)

    def test_different_layouts(self):
        first = TextVectorizer()
        second = TextVectorizer(include_method=True)

        a = first.fit_transform([self.request] * 5)
        b = second.fit_transform([self.request] * 5)

        self.assertNotEqual(a.layout_hash, b.layout_hash)

    def test_invalid_representation(self):
        matrices = (
            np.ones((1, 1), dtype=np.float32),
            csr_matrix((1, 0), dtype=np.float32),
            csr_matrix([[np.nan]], dtype=np.float32),
            csr_matrix([[1]], dtype=np.float64),
        )

        for matrix in matrices:
            with self.subTest(matrix_type=type(matrix)):
                with self.assertRaises(ValueError):
                    RepresentationBatch(matrix, "TXT-v1", "a" * 64)

    def test_invalid_layout_hash(self):
        matrix = csr_matrix([[1]], dtype=np.float32)

        with self.assertRaises(ValueError):
            RepresentationBatch(matrix, "TXT-v1", "invalid")

