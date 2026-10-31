"""Call-local ownership of detached native scalar source and numerical views.

The native capture performs the complete bounded graph read while retaining the
GIL and accepts only exact source classes and immutable scalar buffers. Numeric
callbacks read the detached image. Publication rechecks source content against
that image under the same cumulative native work allowance.
"""

from __future__ import annotations

import time
from contextlib import contextmanager
from contextvars import ContextVar

from discopt._certified_views import SourceRefusal

_ACTIVE = ContextVar("discopt_exact_source_operation", default=None)


class Operation:
    def __init__(self, model, time_limit=None):
        started = time.perf_counter()
        from discopt._rust import model_to_repr

        self.model = model
        remaining = (
            None if time_limit is None else max(0.0, time_limit - (time.perf_counter() - started))
        )
        self.repr = model_to_repr(model, None, remaining)
        self.capture_count = 1
        self.publication_capture_count = 0
        self.operation_reuse_count = 0
        import hashlib

        self.source_sha256 = hashlib.sha256(self.repr.source_content()).hexdigest()
        self._failure = None
        self._nodes = dict(self.repr.source_objects())
        self._canonical = None

    @property
    def canonical(self):
        if self._canonical is None:
            self._canonical, self.root_mapping = self.repr.canonical_repr()
        return self._canonical

    def expr_id(self, expr):
        try:
            return self._nodes[id(expr)]
        except KeyError as exc:
            raise SourceRefusal("expression is outside the captured source image") from exc

    def latch_failure(self, reason):
        if self._failure is None:
            self._failure = str(reason)

    def remaining_time(self):
        """Read the same native deadline, including direct native shortening."""
        if self._failure is not None:
            raise SourceRefusal(self._failure)
        remaining = self.repr.remaining_time()
        return float("inf") if remaining is None else remaining

    def publish(self):
        if self._failure is not None:
            raise SourceRefusal(self._failure)
        try:
            self.remaining_time()
            self.publication_capture_count += 1
            if not self.repr.source_matches(self.model):
                raise SourceRefusal("source changed during the operation")
            self.remaining_time()
        except (SourceRefusal, RuntimeError) as exc:
            self.latch_failure(exc)
            raise


def _active_operation():
    """Binding-only ownership lookup; it reads no source graph content."""
    return _ACTIVE.get()


def current_operation(model):
    active = _ACTIVE.get()
    return active if active is not None and active.model is model else None


@contextmanager
def operation(model, time_limit=None):
    active = _ACTIVE.get()
    if active is not None:
        if active.model is not model:
            active.latch_failure("a fallback cannot replace the operation source")
            raise SourceRefusal("a fallback cannot replace the operation source")
        if active._failure is not None:
            raise SourceRefusal(active._failure)
        active.operation_reuse_count += 1
        try:
            if time_limit is not None:
                active.repr.begin_exact(time_limit)
            yield active
            # Every successful scope validates before returning a view or
            # verdict. Reuse shares the source and allowance, not a bypass.
            active.publish()
        except SourceRefusal as exc:
            active.latch_failure(exc)
            raise
        except RuntimeError as exc:
            if str(exc).startswith("exact-affine:"):
                active.latch_failure(exc)
            raise
        return
    owned = Operation(model, time_limit)
    token = _ACTIVE.set(owned)
    try:
        yield owned
        # A prior explicit point check/publication is not authority for later
        # work. Validate again at the final successful operation boundary.
        owned.publish()
    except SourceRefusal as exc:
        owned.latch_failure(exc)
        raise
    except RuntimeError as exc:
        if str(exc).startswith("exact-affine:"):
            owned.latch_failure(exc)
        raise
    finally:
        _ACTIVE.reset(token)
