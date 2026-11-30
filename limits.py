"""Resource limits for one benchmark run: each run in its own process, killed when it uses
more memory than allowed (status "memout") or runs past the time limit plus a grace period
(status "timeout").  This replaces a size cutoff on the formula: an instance whose encoding
cannot be built within the time and memory of a run is simply a run without a schedule,
as in the SAT competitions.

The solvers enforce the time limit themselves (formula generation included); the hard kill
only stops a run that cannot return in time, for example one that is still generating its
formula.  Memory is the resident set size of the child process (working set on Windows),
sampled every POLL seconds, which includes the memory of the SAT solver.
"""

import multiprocessing as mp
import subprocess
import sys
import time

POLL = 0.2  # seconds between two memory samples


def rss_bytes(pid: int) -> int | None:
    """Resident memory of process `pid` in bytes, or None when it cannot be read."""
    try:
        import psutil
    except ImportError:
        psutil = None
    if psutil is not None:
        try:
            return psutil.Process(pid).memory_info().rss
        except Exception:
            return None
    if sys.platform == "win32":
        return _rss_windows(pid)
    try:  # Linux / macOS: ps reports kilobytes
        out = subprocess.run(["ps", "-o", "rss=", "-p", str(pid)], capture_output=True, text=True, timeout=5)
        return int(out.stdout.strip()) * 1024 if out.stdout.strip() else None
    except Exception:
        return None


def _rss_windows(pid: int) -> int | None:
    import ctypes
    from ctypes import wintypes

    class PMC(ctypes.Structure):
        _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
                    ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t)]

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.OpenProcess.restype = wintypes.HANDLE
    kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    kernel32.K32GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(PMC), wintypes.DWORD]
    kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
    PROCESS_QUERY_LIMITED_INFORMATION, PROCESS_VM_READ = 0x1000, 0x0010
    h = kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION | PROCESS_VM_READ, False, pid)
    if not h:
        return None
    try:
        pmc = PMC()
        pmc.cb = ctypes.sizeof(PMC)
        if not kernel32.K32GetProcessMemoryInfo(h, ctypes.byref(pmc), pmc.cb):
            return None
        return int(pmc.WorkingSetSize)
    finally:
        kernel32.CloseHandle(h)


def _worker(conn, func, args, kwargs) -> None:
    try:
        conn.send(("ok", func(*args, **kwargs)))
    except MemoryError:
        conn.send(("memout", "MemoryError"))
    except Exception as e:  # reported as an error row by the caller
        conn.send(("error", e))
    finally:
        conn.close()


def run_limited(func, args: tuple, kwargs: dict, time_limit: float | None, mem_limit: float | None,
                grace: float) -> tuple[str, object, float, int]:
    """Run func(*args, **kwargs) in a new process.

    Returns (kind, value, elapsed seconds, peak memory in bytes) where kind is
    "ok" (value = the return value), "error" (value = the exception), "memout" or "timeout".
    `mem_limit` is in bytes (None: no limit); the run is killed at time_limit + grace
    (no kill when time_limit is None)."""
    ctx = mp.get_context("spawn")  # the same on Windows, Linux and macOS
    recv, send = ctx.Pipe(duplex=False)
    p = ctx.Process(target=_worker, args=(send, func, args, kwargs), daemon=True)
    t0 = time.perf_counter()
    p.start()
    send.close()
    kill_at = None if time_limit is None else time_limit + grace
    peak, outcome = 0, None
    try:
        while outcome is None:
            if recv.poll(POLL):
                try:
                    outcome = recv.recv()
                except EOFError:  # the child died without sending (killed by the OS)
                    outcome = ("error", RuntimeError(f"worker died (exit code {p.exitcode})"))
                break
            rss = rss_bytes(p.pid) if p.is_alive() else None
            if rss:
                peak = max(peak, rss)
            if mem_limit and rss and rss > mem_limit:
                outcome = ("memout", f"memory {rss / 2**30:.1f} GB > limit {mem_limit / 2**30:.1f} GB")
            elif kill_at is not None and time.perf_counter() - t0 > kill_at:
                outcome = ("timeout", f"killed at {kill_at:.0f} s")
            elif not p.is_alive() and not recv.poll(0):
                p.join()
                outcome = ("error", RuntimeError(f"worker exited with code {p.exitcode} without a result"))
    finally:
        if p.is_alive():
            p.kill()
        p.join(10)
        recv.close()
    return outcome[0], outcome[1], time.perf_counter() - t0, peak


def run_solver(name: str, path: str, time_limit: float | None, opts: dict):
    """Load the instance and run solver `name` on it (the target of an isolated run)."""
    from problem import load_fjs
    from solvers import get_solver
    return get_solver(name)(load_fjs(path), time_limit=time_limit, **opts)
