
import hashlib
import json

import numpy as np

from scipy.sparse import csr_matrix, hstack
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .representation import RepresentationBatch


NUMERIC_COLUMNS = (
    "path_length",
    "query_length",
    "body_length",
    "path_depth",
)


def project_structural(request):
    lengths = []

    for field in ("path", "query", "body"):
        raw = getattr(request, field).raw
        lengths.append(None if raw is None else len(raw))

    depth = sum(
        bool(segment)
        for segment in request.path.raw.split("/")
    )

    return (
        (*lengths, depth),
        request.method.raw,
    )


class StructuralVectorizer:

    def __init__(self):
        self.selected_indices = None
        self.medians = None
        self.scaler = None
        self.encoder = None
        self.layout_hash = None
        self.n_features = None

    @staticmethod
    def _project(requests):
        rows = [
            project_structural(request)
            for request in requests
        ]

        if not rows:
            raise ValueError("Empty request batch")

        numeric = np.asarray(
            [row[0] for row in rows],
            dtype=np.float64,
        )

        categorical = np.asarray(
            [[row[1]] for row in rows],
            dtype=object,
        )

        return numeric, categorical

    def _numeric_matrix(self, numeric):
        if not self.selected_indices:
            return csr_matrix(
                (len(numeric), 0),
                dtype=np.float32,
            )

        values = numeric[:, self.selected_indices]

        imputed = np.where(
            np.isnan(values),
            self.medians,
            values,
        )

        return csr_matrix(
            self.scaler.transform(imputed),
            dtype=np.float32,
        )

    def _transform(self, numeric, categorical):
        matrix = hstack(
            [
                self._numeric_matrix(numeric),
                self.encoder.transform(categorical),
            ],
            format="csr",
            dtype=np.float32,
        )

        matrix.eliminate_zeros()

        return RepresentationBatch(
            matrix=matrix,
            representation_id="STR-v1",
            layout_hash=self.layout_hash,
        )

    def fit_transform(self, requests):
        if self.layout_hash is not None:
            raise ValueError("Vectorizer already fitted")

        numeric, categorical = self._project(requests)

        selected = []
        medians = []

        # Seleccion e imputacion exclusivamente fit-only.
        for index in range(numeric.shape[1]):
            column = numeric[:, index]
            observed = column[~np.isnan(column)]

            if observed.size == 0:
                continue

            if observed.min() == observed.max():
                continue

            selected.append(index)
            medians.append(np.median(observed))

        self.selected_indices = tuple(selected)
        self.medians = np.asarray(
            medians,
            dtype=np.float64,
        )

        if selected:
            values = numeric[:, self.selected_indices]

            imputed = np.where(
                np.isnan(values),
                self.medians,
                values,
            )

            self.scaler = StandardScaler().fit(imputed)

        self.encoder = OneHotEncoder(
            handle_unknown="ignore",
            dtype=np.float32,
            sparse_output=True,
        )

        self.encoder.fit(categorical)

        layout = {
            "version": "STR-v1",
            "numeric_columns": list(self.selected_columns),
            "medians": self.medians.tolist(),
            "mean": (
                self.scaler.mean_.tolist()
                if self.scaler is not None else []
            ),
            "scale": (
                self.scaler.scale_.tolist()
                if self.scaler is not None else []
            ),
            "method_categories": (
                self.encoder.categories_[0].tolist()
            ),
        }

        content = json.dumps(
            layout,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )

        self.layout_hash = hashlib.sha256(
            content.encode("utf-8")
        ).hexdigest()

        batch = self._transform(numeric, categorical)
        self.n_features = batch.n_features

        return batch

    def transform(self, requests):
        if self.layout_hash is None:
            raise ValueError("Vectorizer not fitted")

        numeric, categorical = self._project(requests)

        return self._transform(numeric, categorical)

    @property
    def selected_columns(self):
        if self.selected_indices is None:
            raise ValueError("Vectorizer not fitted")

        return tuple(
            NUMERIC_COLUMNS[index]
            for index in self.selected_indices
        )
