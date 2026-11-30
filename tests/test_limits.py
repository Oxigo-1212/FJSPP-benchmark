"""limits.run_limited: a run in its own process, stopped above a memory limit or after the time limit."""

import time

from limits import rss_bytes, run_limited, run_solver


def _square(x):
    return x * x


def _hog(n_mb):
    blocks = [bytearray(1 << 20) for _ in range(n_mb)]   # n_mb MB, touched
    time.sleep(30)
    return len(blocks)


def _sleep(s):
    time.sleep(s)
    return "late"


def _fail():
    raise ValueError("boom")


def test_ok():
    kind, value, elapsed, _ = run_limited(_square, (7,), {}, 10, None, 5)
    assert (kind, value) == ("ok", 49) and elapsed < 10


def test_memout():
    kind, note, elapsed, peak = run_limited(_hog, (600,), {}, 60, 200 * 2**20, 5)
    assert kind == "memout" and peak > 200 * 2**20 and elapsed < 30, (kind, note, peak)


def test_timeout_kill():
    kind, note, elapsed, _ = run_limited(_sleep, (60,), {}, 1, None, 1)
    assert kind == "timeout" and elapsed < 10, (kind, note, elapsed)


def test_error_is_returned():
    kind, err, _, _ = run_limited(_fail, (), {}, 10, None, 5)
    assert kind == "error" and isinstance(err, ValueError)


def test_rss_of_self():
    import os
    assert rss_bytes(os.getpid()) > 1 << 20


def test_run_solver_isolated():
    kind, r, _, _ = run_limited(run_solver, ("sat", "data/fjsplib/brandimarte/Mk01.fjs", 30,
                                             dict(backend="cadical195", encoding="dang", search="descent")), {}, 30, 2 * 2**30, 5)
    assert kind == "ok" and r.status == "optimal" and r.makespan == 40
