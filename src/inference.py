
from collections.abc import Mapping

from .estimator import BaseEstimator, PredictionBatch
from .representation import TextVectorizer
from .validation import parse_http_json


def infer_http_json(
    content: bytes,
    *,
    vectorizer: TextVectorizer,
    estimator: BaseEstimator,
    field_limits: Mapping[str, int],
    max_request_bytes: int,
    max_message_bytes: int,
) -> PredictionBatch:

    request = parse_http_json(
        content,
        max_message_bytes=max_message_bytes,
        field_limits=field_limits,
        max_request_bytes=max_request_bytes,
    )

    # Reutilizamos exclusivamente los componentes ajustados.
    batch = vectorizer.transform([request])

    return estimator.predict_with_scores(batch)
