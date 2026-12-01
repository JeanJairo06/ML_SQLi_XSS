
import hashlib
import json

import numpy as np

from scipy.sparse import csr_matrix
from sklearn.preprocessing import StandardScaler

from .contracts import HttpRequest
from .extractor_oe3 import extract_record
from .representation import RepresentationBatch
from .validation import HTTP_FIELDS


FEATURE_IDS = tuple(
    f"FEAT-{index:03d}"
    for index in range(8, 18)
)

MANUAL_FIELDS = ("path", "query", "body")

MANUAL_REPRESENTATIONS = (
    "R1-A",
    "R1-B",
    "R1-C",
    "R1-D",
)


def manual_columns(
    representation_id: str,
) -> tuple[tuple[str, str], ...]:

    if representation_id not in MANUAL_REPRESENTATIONS:
        raise ValueError("Unsupported manual representation")

    columns = []

    for feature in FEATURE_IDS:
        for field in MANUAL_FIELDS:

            if representation_id == "R1-B":
                if field == "path" and feature != "FEAT-017":
                    continue

            if representation_id == "R1-C":
                if field == "body" and feature in (
                    "FEAT-008",
                    "FEAT-009",
                    "FEAT-010",
                ):
                    continue

            if representation_id == "R1-D":
                if field == "path":
                    continue

            columns.append((feature, field))

    return tuple(columns)


def project_manual(
    request: HttpRequest,
    *,
    representation_id: str,
) -> tuple[float | None, ...]:

    columns = manual_columns(representation_id)

    record = {
        "predictors": {
            field: getattr(request, field).raw
            for field in HTTP_FIELDS
        },
        "capture_status": {
            field: getattr(request, field).state.value
            for field in HTTP_FIELDS
        },
    }

    profile = (
        "legacy_scope_v02"
        if representation_id == "R1-B"
        else "fieldwise_path_v03"
    )

    extracted = extract_record(
        record,
        profile=profile,
    )

    features = extracted["features"]
    values = []

    for feature, field in columns:
        value = features[feature]["by_field"][field]

        values.append(
            None if value is None else float(value)
        )

    return tuple(values)


class ManualVectorizer:

    def __init__(self, *, representation_id="R1-A"):
        self.representation_id = representation_id
        self.columns = manual_columns(representation_id)

        self.selected_indices = None
        self.medians = None
        self.scaler = None
        self.layout_hash = None
        self.n_features = None

    def _project(self, requests):
        rows = [
            project_manual(
                request,
                representation_id=self.representation_id,
            )
            for request in requests
        ]

        if not rows:
            raise ValueError("Empty request batch")

        matrix = np.asarray(rows, dtype=np.float64)

        if matrix.shape != (len(rows), len(self.columns)):
            raise ValueError("Invalid manual dimensions")

        if np.isinf(matrix).any():
            raise ValueError("Infinite manual values")

        return matrix

    @staticmethod
    def _impute(matrix, medians):
        return np.where(
            np.isnan(matrix),
            medians,
            matrix,
        )

    def fit_transform(self, requests):
        if self.scaler is not None:
            raise ValueError("Vectorizer already fitted")

        matrix = self._project(requests)

        selected = []
        medians = []

        # Seleccionamos columnas usando solo el ajuste.
        for index in range(matrix.shape[1]):
            column = matrix[:, index]
            observed = column[~np.isnan(column)]

            if observed.size == 0:
                continue

            if observed.min() == observed.max():
                continue

            selected.append(index)
            medians.append(np.median(observed))

        if not selected:
            raise ValueError("Empty manual representation")

        selected = tuple(selected)
        medians = np.asarray(medians, dtype=np.float64)

        imputed = self._impute(
            matrix[:, selected],
            medians,
        )

        scaler = StandardScaler()
        scaled = scaler.fit_transform(imputed)

        layout = {
            "version": "MAN-v1",
            "extractor_version": "0.3",
            "representation_id": self.representation_id,
            "columns": [
                self.columns[index]
                for index in selected
            ],
            "medians": medians.tolist(),
            "mean": scaler.mean_.tolist(),
            "scale": scaler.scale_.tolist(),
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
            matrix=csr_matrix(
                scaled, dtype=np.float32
            ),
            representation_id="MAN-v1",
            layout_hash=layout_hash,
        )

        self.selected_indices = selected
        self.medians = medians
        self.scaler = scaler
        self.layout_hash = layout_hash
        self.n_features = batch.n_features

        return batch

    def transform(self, requests):
        if self.scaler is None:
            raise ValueError("Vectorizer not fitted")

        matrix = self._project(requests)

        imputed = self._impute(
            matrix[:, self.selected_indices],
            self.medians,
        )

        scaled = self.scaler.transform(imputed)

        return RepresentationBatch(
            matrix=csr_matrix(
                scaled, dtype=np.float32
            ),
            representation_id="MAN-v1",
            layout_hash=self.layout_hash,
        )

    @property
    def selected_columns(self):
        if self.selected_indices is None:
            raise ValueError("Vectorizer not fitted")

        return tuple(
            self.columns[index]
            for index in self.selected_indices
        )
