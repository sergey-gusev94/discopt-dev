"""Read-only representations are reused only inside one source operation.

Each standalone call captures current content. No identity-based representation
or exact certificate survives operation exit, mutation, copy, or pickle.
"""

from __future__ import annotations

from typing import Any

__all__ = ["readonly_model_repr"]


def readonly_model_repr(model) -> Any:
    from discopt._rust import model_to_repr
    from discopt._source_capture import current_operation

    active = current_operation(model)
    if active is not None:
        return active.repr
    return model_to_repr(model, None)
