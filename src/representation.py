
from .contracts import HttpRequest
import numpy as np

from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

TEXT_FIELDS = ("path", "query", "body")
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


class TextVectorizer:

    def __init__(
        self,
        *,
        include_method: bool = False,
        ngram_range: tuple[int, int] = (3, 3),
    ):
        if ngram_range not in ((3, 3), (3, 5)):
            raise ValueError("Unsupported n-gram range")

        self.fields = (
            FULL_TEXT_FIELDS if include_method else TEXT_FIELDS
        )
        self.include_method = include_method
        self.ngram_range = ngram_range
        self.vectorizers = None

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
            project_text(
                request,
                include_method=self.include_method,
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

        self.vectorizers = vectorizers

        return normalize(matrix, norm="l2", copy=False)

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

        return normalize(
            self._combine(blocks),
            norm="l2",
            copy=False,
        )

    @staticmethod
    def _combine(blocks):
        return hstack(
            blocks,
            format="csr",
            dtype=np.float32,
        )
