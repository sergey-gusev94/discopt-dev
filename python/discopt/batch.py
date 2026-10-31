"""Serial batches retain each qualified Model.solve result and source owner.

Parallel copied-model result transfer is suspended until its parent-source,
serialization, mapping and publication contract is qualified.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any, Iterable, cast

if TYPE_CHECKING:
    from discopt.modeling.core import Model, SolveResult

logger = logging.getLogger(__name__)
__all__ = ["solve_batch"]


def _error_result(message: str) -> "SolveResult":
    """A failed-solve placeholder carrying the reason (see ``SolveResult.error``)."""
    from discopt.modeling.core import SolveResult

    return SolveResult(status="error", error=message, bound_valid=False, gap_certified=False)


def _solve_locally(model: "Model", kwargs: dict) -> "SolveResult":
    """Solve in this process, capturing a failure as an error result."""
    try:
        return cast("SolveResult", model.solve(**kwargs))
    except (KeyboardInterrupt, SystemExit):  # pragma: no cover
        raise
    except BaseException as exc:  # noqa: BLE001 - see ``_solve_serialized``
        logger.warning("solve_batch: model %r failed: %s", model.name, exc)
        return _error_result(f"{type(exc).__name__}: {exc}")


def solve_batch(
    models: Iterable["Model"],
    *,
    workers: int = 1,
    start_method: str = "spawn",
    **solve_kwargs: Any,
) -> list["SolveResult"]:
    """Solve local models in input order; refuse parallel certificate transfer.

    One model uses its local solve even when more workers are requested.
    A failed local model produces an error result without aborting later models.
    The retained start_method option has no effect on local operation.
    """
    from discopt.modeling.core import Model

    model_list = list(models)
    for idx, model in enumerate(model_list):
        if not isinstance(model, Model):
            raise TypeError(
                f"solve_batch: models[{idx}] is a {type(model).__name__}, expected a Model"
            )
    if not isinstance(workers, int) or workers < 1:
        raise ValueError(f"solve_batch: workers must be a positive int, got {workers!r}")
    if solve_kwargs.get("stream"):
        raise ValueError("solve_batch does not support stream=True")
    if workers > 1 and len(model_list) > 1:
        from discopt._certified_views import suspend

        suspend("parallel solve_batch result transfer")
    return [_solve_locally(model, solve_kwargs) for model in model_list]
