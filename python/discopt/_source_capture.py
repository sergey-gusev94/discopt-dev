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
        self._scope_depth = 1
        self._label_prepared = False
        self._label_results = []
        self._label_owned_results = ()
        self._label_publication_final = False
        self.repr._pin_label_owner(self, model)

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

    def prepare_exact_label(self):
        """Reserve explicit Python result work before native numeric storage.

        exact_label_root receives this operation's actual active scope count
        and preflights native and public storage on the same spent owner.
        """
        self.remaining_time()
        self._label_prepared = True
        self.remaining_time()

    def stage_exact_label(self, result, proof, started):
        """Retain this same result and its source pins until outer publication."""
        self.remaining_time()
        if not self._label_prepared:
            raise SourceRefusal("exact_label public work was not reserved")
        self.repr._stage_label(self, result, proof, started)
        self.remaining_time()

    def _withdraw_labels(self, reason, retained=None, model=None):
        labels = self._label_owned_results if retained is None else retained
        try:
            message = str(reason)
        except BaseException:
            message = "exact_label operation failed"
        for result, _proof, _started in labels:
            result._withdraw_exact_label(message)
        if model is not None or self._label_prepared:
            # The exact captured model owns this cache slot. Avoid user setters.
            object.__getattribute__(self.model if model is None else model, "__dict__")["_last_solve_result"] = None
        for result, _proof, started in labels:
            result.wall_time = time.perf_counter() - started

    def _publish_labels(self, *, final, expected, representation, model):
        """Narrow label boundary; unrelated routes keep their existing policy."""
        # Keep the actual population even if hookable preparation edits its
        # mutable inspection list. The immutable owner tuple predates all hooks.
        _owner, fields, staged, retained = expected
        try:
            import gc
            was_enabled = gc.isenabled()
            try:
                gc.disable()
                self.remaining_time()
                # Withdrawal precedes timing updates: a missing normalized wall
                # field must not be restored into an otherwise certified tuple.
                for result, proof, _started in retained:
                    result._validate_exact_label(self, proof)
                # Prepare every tracked allocating conversion/telemetry field before
                # the final native source recapture. Native validate rechecks the
                # final original-order point and authoritative scalar on each scope.
                for result, proof, _started in retained:
                    stats = result.solver_stats
                    stats["exact_source"] = self.repr.exact_status()
                    stats["exact_source_stage"] = "before-current-source-publication"
                    stats["publication_capture_count"] = self.publication_capture_count + 1
                for result, _proof, started in retained:
                    result.wall_time = time.perf_counter() - started
                self._label_publication_final = final
                self.publication_capture_count += 1
            finally:
                if was_enabled:
                    gc.enable()
            # The final complete validation runs inside native preparation,
            # after this clock anchor and every hookable import/owner lookup.
            if not representation.source_matches(model, expected):
                raise SourceRefusal("source changed during the operation")
            # Native source_matches performs final timing and cache reference
            # writes under the GIL after its last charged source/deadline check.
            # There are no Python conversions or cache writes after it returns.
        except BaseException as exc:
            # Use the pinned population and original model even if the owner's
            # current namespace no longer contains its original fields.
            try:
                representation._withdraw_label_owner(exc)
            except BaseException:
                pass
            raise


    def latch_failure(self, reason, retained=None, model=None):
        if model is not None:
            # Namespace restoration is preparation; original-population cleanup
            # follows it even if the namespace or live stage fields changed.
            self._withdraw_labels(reason, retained, model)
            object.__getattribute__(self, "__dict__")["_failure"] = "exact_label operation failed"
            return
        if self._failure is None:
            self._failure = str(reason)
        self._withdraw_labels(self._failure, retained)

    def remaining_time(self):
        """Read the same native deadline, including direct native shortening."""
        if self._failure is not None:
            raise SourceRefusal(self._failure)
        remaining = self.repr.remaining_time()
        return float("inf") if remaining is None else remaining

    def publish(self, *, final=False, _representation=None, _model=None):
        representation = self.repr if _representation is None else _representation
        model = self.model if _model is None else _model
        expected = representation._label_expected()
        if expected is not None:
            self._publish_labels(final=final, expected=expected,
                                 representation=representation, model=model)
            return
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
        if active._label_owned_results:
            active.latch_failure("additional publication scope after exact_label staging")
            raise SourceRefusal("additional publication scope after exact_label staging")
        active.operation_reuse_count += 1
        active._scope_depth += 1
        representation = active.repr
        scope_failed = False
        try:
            if time_limit is not None:
                active.repr.begin_exact(time_limit)
            yield active
            # Every successful scope validates before returning a view or
            # verdict. Reuse shares the source and allowance, not a bypass.
            active.publish(_representation=representation, _model=model)
        except BaseException as exc:
            scope_failed = True
            try:
                representation._withdraw_label_owner(exc)
            except BaseException:
                # Native cleanup retains the original population; delivery of
                # the operation's exception takes precedence over diagnostics.
                pass
            raise
        finally:
            try:
                active._scope_depth -= 1
            except BaseException as exc:
                try:
                    representation._withdraw_label_owner(exc)
                except BaseException:
                    pass
                if not scope_failed:
                    raise
        return
    owned = Operation(model, time_limit)
    representation = owned.repr
    token = None
    operation_failed = False
    try:
        token = _ACTIVE.set(owned)
        yield owned
        # A prior explicit point check/publication is not authority for later
        # work. Validate again at the final successful operation boundary.
        owned.publish(final=True, _representation=representation, _model=model)
    except BaseException as exc:
        operation_failed = True
        try:
            representation._withdraw_label_owner(exc)
        except BaseException:
            pass
        raise
    finally:
        try:
            if token is not None:
                _ACTIVE.reset(token)
        except BaseException as exc:
            try:
                representation._withdraw_label_owner(exc)
            except BaseException:
                pass
            if not operation_failed:
                operation_failed = True
                raise
        finally:
            try:
                representation._release_label_owner()
            except BaseException:
                if not operation_failed:
                    raise
