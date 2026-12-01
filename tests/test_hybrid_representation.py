
import unittest

import numpy as np

from scipy.sparse import csr_matrix
from src.representation import RepresentationBatch
from src.hybrid_representation import (
    HybridVectorizer,
    HYBRID_REPRESENTATIONS,
)


class TestHybridVectorizer(unittest.TestCase):

    @staticmethod
    def make_batch(values, representation_id):
        return RepresentationBatch(
            matrix=csr_matrix(
                values,
                dtype=np.float32,
            ),
            representation_id=representation_id,
            layout_hash="a" * 64,
        )

    def test_supported_representations(self):
        self.assertEqual(
            HYBRID_REPRESENTATIONS,
            {
                "R2-A": "R1-A",
                "R2-B": "R1-C",
            },
        )

        for representation in HYBRID_REPRESENTATIONS:
            vectorizer = HybridVectorizer(
                representation_id=representation,
            )

            self.assertEqual(
                vectorizer.representation_id,
                representation,
            )

    def test_block_normalization(self):
        text = self.make_batch(
            [[3, 4], [0, 0]],
            "TXT-v1",
        )

        manual = self.make_batch(
            [[6, 8], [0, 2]],
            "MAN-v1",
        )

        matrix = HybridVectorizer._combine(
            text, manual
        )

        self.assertIsInstance(matrix, csr_matrix)
        self.assertEqual(matrix.dtype, np.float32)
        self.assertEqual(matrix.shape, (2, 4))

        np.testing.assert_allclose(
            matrix.toarray(),
            [
                [0.6, 0.8, 0.6, 0.8],
                [0.0, 0.0, 0.0, 1.0],
            ],
            atol=1e-6,
        )

    def test_empty_blocks_preserved(self):
        text = self.make_batch(
            [[0, 0]],
            "TXT-v1",
        )

        manual = self.make_batch(
            [[0, 0]],
            "MAN-v1",
        )

        matrix = HybridVectorizer._combine(
            text, manual
        )

        self.assertEqual(matrix.shape, (1, 4))
        self.assertEqual(matrix.nnz, 0)

    def test_invalid_state(self):
        with self.assertRaises(ValueError):
            HybridVectorizer(
                representation_id="unknown",
            )

        with self.assertRaises(ValueError):
            HybridVectorizer().transform([None])

        text = self.make_batch(
            [[1], [2]],
            "TXT-v1",
        )

        manual = self.make_batch(
            [[1]],
            "MAN-v1",
        )

        with self.assertRaisesRegex(
            ValueError, "Hybrid row mismatch"
        ):
            HybridVectorizer._combine(
                text, manual
            )
