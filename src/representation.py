
import hashlib
import json
import re
from dataclasses import dataclass

import numpy as np
from scipy.sparse import csr_matrix, hstack, isspmatrix_csr
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

from .contracts import HttpRequest


TEXT_FIELDS = ("path", "query", "body")
CONTENT_TEXT_FIELDS = ("query", "body")
FULL_TEXT_FIELDS = ("method", *TEXT_FIELDS)
MAX_TEXT_LENGTH = 8192


def project_text(
    request: HttpRequest,
    *,
    include_method: bool = False,
) -> tuple[str, ...]:

    fields = FULL_TEXT_FIELDS if include_method else TEXT_FIELDS

    # Conservamos los campos separados y el texto original.
    return tuple(
        (getattr(request, name).raw or "")[:MAX_TEXT_LENGTH]
        for name in fields
    )


@dataclass(frozen=True, slots=True)
class RepresentationBatch:
    matrix: csr_matrix
    representation_id: str
    layout_hash: str

    def __post_init__(self):
        if not isspmatrix_csr(self.matrix):
            raise ValueError("Expected CSR matrix")

        if self.matrix.dtype != np.float32:
            raise ValueError("Expected float32 matrix")

        if self.n_rows == 0 or self.n_features == 0:
            raise ValueError("Empty representation")

        if not np.isfinite(self.matrix.data).all():
            raise ValueError("Non-finite representation values")

        if not self.representation_id:
            raise ValueError("Invalid representation ID")

        if not re.fullmatch(r"[0-9a-f]{64}", self.layout_hash):
            raise ValueError("Invalid layout hash")

    @property
    def n_rows(self) -> int:
        return self.matrix.shape[0]

    @property
    def n_features(self) -> int:
        return self.matrix.shape[1]


class TextVectorizer:

    def __init__(
        self,
        *,
        include_method=False,
        ngram_range=(3, 3),
        content_only=False,
        context_field=None,
    ):
        if ngram_range not in ((3, 3), (3, 5)):
            raise ValueError("Unsupported n-gram range")

        if context_field not in (None, "method", "path"):
            raise ValueError("Unsupported context field")

        if context_field is not None:
            if include_method or content_only:
                raise ValueError("Incompatible field selection")

            self.fields = (context_field,)

        elif include_method and content_only:
            raise ValueError("Incompatible field selection")

        elif content_only:
            self.fields = CONTENT_TEXT_FIELDS

        else:
            self.fields = (
                FULL_TEXT_FIELDS
                if include_method
                else TEXT_FIELDS
            )

        self.include_method = "method" in self.fields
        self.ngram_range = ngram_range
        self.vectorizers = None
        self.layout_hash = None
        self.n_features = None


    def _create_vectorizer(self, field):
        return TfidfVectorizer(
            analyzer="char",
            ngram_range=self.ngram_range,
            min_df=5,
            max_features=64 if field == "method" else 10000,
            lowercase=False,
            sublinear_tf=False,
            smooth_idf=True,
            norm=None,
            dtype=np.float32,
        )

    def _project(self, requests):
        return [
            tuple(
                (getattr(request, field).raw or "")[
                    :MAX_TEXT_LENGTH
                ]
                for field in self.fields
            )
            for request in requests
        ]

    def fit_transform(self, requests):
        if self.vectorizers is not None:
            raise ValueError("Vectorizer already fitted")

        rows = self._project(requests)

        if len(rows) < 5:
            raise ValueError("Insufficient training records")

        blocks = []
        vectorizers = {}

        # Ajustamos un vocabulario independiente por campo.
        for index, field in enumerate(self.fields):
            documents = [row[index] for row in rows]
            vectorizer = self._create_vectorizer(field)

            try:
                block = vectorizer.fit_transform(documents)
            except ValueError as error:
                if not str(error).startswith((
                    "empty vocabulary",
                    "After pruning, no terms remain",
                )):
                    raise

                vectorizer = None
                block = csr_matrix(
                    (len(rows), 0), dtype=np.float32
                )

            vectorizers[field] = vectorizer
            blocks.append(block)

        matrix = self._combine(blocks)

        if matrix.shape[1] == 0:
            raise ValueError("Empty training representation")

        layout_hash = self._calculate_layout_hash(vectorizers)

        batch = RepresentationBatch(
            matrix=normalize(matrix, norm="l2", copy=False),
            representation_id="TXT-v1",
            layout_hash=layout_hash,
        )

        self.vectorizers = vectorizers
        self.layout_hash = layout_hash
        self.n_features = batch.n_features

        return batch

    def transform(self, requests):
        if self.vectorizers is None:
            raise ValueError("Vectorizer not fitted")

        rows = self._project(requests)

        if not rows:
            raise ValueError("Empty request batch")

        blocks = []

        for index, field in enumerate(self.fields):
            vectorizer = self.vectorizers[field]

            if vectorizer is None:
                block = csr_matrix(
                    (len(rows), 0), dtype=np.float32
                )
            else:
                documents = [row[index] for row in rows]
                block = vectorizer.transform(documents)

            blocks.append(block)

        matrix = normalize(
            self._combine(blocks),
            norm="l2",
            copy=False,
        )

        if matrix.shape[1] != self.n_features:
            raise ValueError("Representation dimension mismatch")

        return RepresentationBatch(
            matrix=matrix,
            representation_id="TXT-v1",
            layout_hash=self.layout_hash,
        )

    @staticmethod
    def _combine(blocks):
        return hstack(
            blocks,
            format="csr",
            dtype=np.float32,
        )


    def _calculate_layout_hash(self, vectorizers):
        layout = {
            "hash_version": "2",
            "representation": "TXT-v1",
            "ngram_range": self.ngram_range,
            "max_text_length": MAX_TEXT_LENGTH,
            "fields": [],
        }

        for field in self.fields:
            vectorizer = vectorizers[field]

            layout["fields"].append({
                "name": field,
                "features": (
                    vectorizer.get_feature_names_out().tolist()
                    if vectorizer is not None
                    else []
                ),
                "idf": (
                    vectorizer.idf_.tolist()
                    if vectorizer is not None
                    else []
                ),
            })

        content = json.dumps(
            layout,
            ensure_ascii=True,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )

        return hashlib.sha256(
            content.encode("utf-8")
        ).hexdigest()


    def validate_fitted_state(self) -> None:
        if self.vectorizers is None:
            raise ValueError("Vectorizer not fitted")

        current_hash = self._calculate_layout_hash(
            self.vectorizers
        )

        if current_hash != self.layout_hash:
            raise ValueError("Vectorizer state mismatch")
