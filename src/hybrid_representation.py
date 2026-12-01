
import hashlib
import json

import numpy as np

from scipy.sparse import hstack
from sklearn.preprocessing import normalize

from .representation import (
    RepresentationBatch,
    TextVectorizer,
)
from .manual_representation import ManualVectorizer


HYBRID_REPRESENTATIONS = {
    "R2-A": "R1-A",
    "R2-B": "R1-C",
}


class HybridVectorizer:

    def __init__(self, *, representation_id="R2-A"):
        if representation_id not in HYBRID_REPRESENTATIONS:
            raise ValueError("Unsupported hybrid representation")

        self.representation_id = representation_id

        self.text_vectorizer = None
        self.manual_vectorizer = None
        self.layout_hash = None
        self.n_features = None

    @staticmethod
    def _combine(text_batch, manual_batch):
        if text_batch.n_rows != manual_batch.n_rows:
            raise ValueError("Hybrid row mismatch")

        # Normalizamos cada bloque independientemente.
        text_matrix = normalize(
            text_batch.matrix,
            norm="l2",
            axis=1,
        )

        manual_matrix = normalize(
            manual_batch.matrix,
            norm="l2",
            axis=1,
        )

        # Concatenacion dispersa sin densificar TF-IDF.
        matrix = hstack(
            [text_matrix, manual_matrix],
            format="csr",
            dtype=np.float32,
        )

        matrix.eliminate_zeros()

        return matrix

    def fit_transform(self, requests):
        if self.layout_hash is not None:
            raise ValueError("Vectorizer already fitted")

        requests = list(requests)

        text_vectorizer = TextVectorizer(
            include_method=True,
            ngram_range=(3, 3),
        )

        manual_vectorizer = ManualVectorizer(
            representation_id=HYBRID_REPRESENTATIONS[
                self.representation_id
            ]
        )

        text_batch = text_vectorizer.fit_transform(requests)

        manual_batch = manual_vectorizer.fit_transform(requests)

        matrix = self._combine(
            text_batch,
            manual_batch,
        )

        layout = {
            "version": "HYB-v1",
            "representation_id": self.representation_id,
            "text_layout": text_batch.layout_hash,
            "manual_layout": manual_batch.layout_hash,
            "text_features": text_batch.n_features,
            "manual_features": manual_batch.n_features,
            "block_weights": [1.0, 1.0],
            "normalization": "l2_per_block",
        }

        content = json.dumps(
            layout,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )

        layout_hash = hashlib.sha256(
            content.encode("utf-8")
        ).hexdigest()

        batch = RepresentationBatch(
            matrix=matrix,
            representation_id="HYB-v1",
            layout_hash=layout_hash,
        )

        self.text_vectorizer = text_vectorizer
        self.manual_vectorizer = manual_vectorizer
        self.layout_hash = layout_hash
        self.n_features = batch.n_features

        return batch

    def transform(self, requests):
        if self.layout_hash is None:
            raise ValueError("Vectorizer not fitted")

        requests = list(requests)

        text_batch = self.text_vectorizer.transform(requests)

        manual_batch = self.manual_vectorizer.transform(requests)

        matrix = self._combine(
            text_batch,
            manual_batch,
        )

        return RepresentationBatch(
            matrix=matrix,
            representation_id="HYB-v1",
            layout_hash=self.layout_hash,
        )
