
from .contracts import HttpRequest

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
