"""Regression tests for jkitchin/discopt#2403 and python/cpython#142183."""

import sys
import threading
from concurrent.futures import ThreadPoolExecutor

import pytest
from discopt import solver as S

_AFFECTED = S._stack_chunks_thrash()


@pytest.mark.smoke
def test_version_gate():
    gate = S._stack_chunks_thrash
    assert gate("cpython", (3, 12, 13))
    # The 3.13 backport, python/cpython#146123, is first in v3.13.13.
    assert gate("cpython", (3, 13, 12))
    assert not gate("cpython", (3, 13, 13))
    assert not gate("cpython", (3, 13, 18))
    assert gate("cpython", (3, 14, 3))
    assert not gate("cpython", (3, 14, 4))
    assert not gate("cpython", (3, 15, 0))
    assert not gate("pypy", (3, 12, 0))


@pytest.mark.smoke
def test_solve_model_wraps_only_the_body_on_affected_interpreters():
    # The deep-recursion wrapper may switch threads before entering the body.
    chain = []
    fn = S.solve_model
    while hasattr(fn, "__wrapped__"):
        chain.append(fn.__code__.co_qualname)
        fn = fn.__wrapped__
    assert fn.__code__.co_name == "solve_model"
    positions = [i for i, q in enumerate(chain) if q.startswith("_runs_in_fresh_stack_chunk.")]
    assert positions == ([len(chain) - 1] if _AFFECTED else [])


@pytest.mark.smoke
def test_unaffected_interpreters_keep_the_original_callable(monkeypatch):
    monkeypatch.setattr(S, "_stack_chunks_thrash", lambda: False)

    def fn():
        pass

    assert S._runs_in_fresh_stack_chunk(fn) is fn


@pytest.mark.smoke
@pytest.mark.skipif(not _AFFECTED, reason="workaround inactive")
def test_one_chunk_per_outer_call_on_each_thread(monkeypatch):
    calls = []
    trampoline = S._fresh_chunk_call

    def record(fn, args, kwargs):
        calls.append(threading.get_ident())
        return trampoline(fn, args, kwargs)

    monkeypatch.setattr(S, "_fresh_chunk_call", record)
    token = object()
    error = RuntimeError("nested failure")

    @S._runs_in_fresh_stack_chunk
    def inner(value, *, fail=False):
        if fail:
            raise error
        return value

    @S._runs_in_fresh_stack_chunk
    def outer():
        with ThreadPoolExecutor(max_workers=1) as worker:
            assert worker.submit(inner, token).result() is token
        inner(token, fail=True)

    with pytest.raises(RuntimeError) as caught:
        outer()
    assert caught.value is error
    # Re-enter after an exception, then after a normal return.
    assert inner(token) is token
    assert inner(token) is token
    main = threading.get_ident()
    assert len(calls) == 4
    assert calls[0] == calls[2] == calls[3] == main
    assert calls[1] != main


@pytest.mark.smoke
@pytest.mark.skipif(not _AFFECTED, reason="workaround inactive")
@pytest.mark.skipif(sys.platform not in {"linux", "darwin"}, reason="needs minor fault counts")
@pytest.mark.parametrize("leaf_slots", [200, 8192])
def test_stack_headroom_across_caller_depths(leaf_slots):
    """Exercise a normal hot call and one needing 64 KiB of headroom on 64-bit CPython."""
    import resource
    import struct

    usage = getattr(resource, "RUSAGE_THREAD", resource.RUSAGE_SELF)
    calls = 1000

    def leaf(i):
        return i + 1

    leaf.__code__ = leaf.__code__.replace(co_stacksize=leaf_slots)

    def hot():
        n = 0
        for _ in range(calls):
            n = leaf(n)
        return n

    def caller(fn):
        return fn()

    code = caller.__code__

    def sweep(fn):
        faults = []
        # Sweep a 16 KiB chunk in steps smaller than the normal leaf frame.
        for pad in range(0, 16 * 1024 // struct.calcsize("P") + 1, 64):
            caller.__code__ = code.replace(co_stacksize=code.co_stacksize + pad)
            before = resource.getrusage(usage).ru_minflt
            assert caller(fn) == calls
            faults.append(resource.getrusage(usage).ru_minflt - before)
        return faults

    # Start with an ordinary chunk regardless of the test runner's own stack.
    with ThreadPoolExecutor(max_workers=1) as worker:
        control = worker.submit(sweep, hot).result()
        fixed = worker.submit(sweep, S._runs_in_fresh_stack_chunk(hot)).result()
    assert max(control) >= calls // 2, control
    assert max(fixed) < calls // 20, fixed
