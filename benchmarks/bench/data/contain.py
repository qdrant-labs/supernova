"""Run each I/O tuning setting in a memory-capped cgroup v2.

Memory and swap limits contain out-of-memory failures within the setting.
Group OOM handling terminates its driver and readers together, allowing
the tuning process and node services to continue.

Child processes wait until cgroup membership is established and verified
before executing. Descendant processes inherit the cgroup.

Supports direct access to a writable cgroup parent or passwordless sudo.
BENCH_TUNE_CGROUP_PARENT overrides the default parent.

If neither access method works, the caller must warn and fall back to
coarse memory checks.
"""

from __future__ import annotations

import os
import re
import signal
import subprocess
import threading
import time

CGROUP_ROOT = "/sys/fs/cgroup"
PARENT_ENV = "BENCH_TUNE_CGROUP_PARENT"
# what the cap leaves free besides the margin fraction: the driver, the OS, the node's agents
MIN_HEADROOM_BYTES = 4 << 30
# how long to wait for a killed cgroup to empty before removing it
EMPTY_TIMEOUT_S = 30
# the shell prologue that waits for the move (see the module docstring)
WAIT_SH = 'read -r _go || exit 97; exec "$@"'
# every cgroup this module makes is named STALE_PREFIX<driver pid>-...: how a later tune finds
# the ones a dead driver left
STALE_PREFIX = "bench-tune-"


class ContainmentError(RuntimeError):
    pass


def mem_info() -> dict:
    """/proc/meminfo in bytes (empty where there is none)."""
    out = {}
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                k, v = line.split(":", 1)
                out[k] = int(v.split()[0]) * 1024
    except OSError:
        pass
    return out


def default_cap(margin: float, info: dict | None = None) -> int | None:
    """The memory one setting may use: MemAvailable now, less `margin` of MemTotal (at least
    MIN_HEADROOM_BYTES) kept for the driver and the system. None without /proc/meminfo."""
    m = mem_info() if info is None else info
    if "MemAvailable" not in m:
        return None
    keep = max(MIN_HEADROOM_BYTES, int(margin * m.get("MemTotal", 0)))
    return max(1 << 30, m["MemAvailable"] - keep)


class _Writer:
    """Writes cgroup files directly, or through `sudo -n`."""

    def __init__(self, sudo: bool, run=subprocess.run):
        self.sudo, self._run = sudo, run

    def _sudo(self, argv, data=None):
        r = self._run(["sudo", "-n", *argv], input=data, capture_output=True, text=True)
        if r.returncode != 0:
            raise ContainmentError(f"sudo -n {' '.join(argv)}: exit {r.returncode}: "
                                   f"{(r.stderr or '').strip()[:200]}")

    def mkdir(self, path):
        if self.sudo:
            self._sudo(["mkdir", path])
        else:
            os.mkdir(path)

    def write(self, path, text):
        if self.sudo:
            self._sudo(["tee", path], data=text)
        else:
            with open(path, "w") as f:
                f.write(text)

    def rmdir(self, path):
        if self.sudo:
            self._sudo(["rmdir", path])
        else:
            os.rmdir(path)

    def kill(self, path):
        """SIGKILL every process in cgroup `path`: cgroup.kill where the kernel has it, else
        each pid in cgroup.procs."""
        if os.path.exists(os.path.join(path, "cgroup.kill")):
            self.write(os.path.join(path, "cgroup.kill"), "1")
            return
        pids = (_read(os.path.join(path, "cgroup.procs")) or "").split()
        if not pids:
            return
        if self.sudo:
            self._sudo(["kill", "-9", *pids])
            return
        for p in pids:
            try:
                os.kill(int(p), signal.SIGKILL)
            except (ProcessLookupError, ValueError):
                pass


def _read(path):
    try:
        with open(path) as f:
            return f.read()
    except OSError:
        return None


def pid_alive(pid: int) -> bool:
    """Whether a process with this pid exists (one of another user's counts as alive)."""
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _remove_path(w: _Writer, path: str) -> str | None:
    """Remove cgroup `path` once its processes are gone (a killed one takes a moment); the
    reason when it could not be."""
    deadline = time.monotonic() + EMPTY_TIMEOUT_S
    while time.monotonic() < deadline:
        ev = _read(os.path.join(path, "cgroup.events"))
        if ev is None or "populated 0" in ev:
            break
        time.sleep(0.1)
    try:
        if os.path.isdir(path):
            w.rmdir(path)
    except (OSError, ContainmentError) as e:
        return f"{path} not removed: {e}"
    return None


def events(text: str | None) -> dict:
    """memory.events as {key: count}."""
    out = {}
    for line in (text or "").splitlines():
        k, _, v = line.partition(" ")
        if v.strip().isdigit():
            out[k] = int(v)
    return out


class Containment:
    """Memory-capped cgroups under `parent`, one per contained run (see the module
    docstring)."""

    def __init__(self, parent: str, cap_bytes: int, sudo: bool, run=subprocess.run):
        self.parent, self.cap, self.sudo = parent, int(cap_bytes), sudo
        self.w = _Writer(sudo, run)
        self.kind = f"cgroup v2 under {parent} ({'sudo -n' if sudo else 'direct'})"
        self._n = 0
        self.live: dict[str, Cgroup] = {}   # made and not yet removed

    def describe(self) -> str:
        return (f"{self.kind}, memory.max per setting = MemAvailable before it less the margin "
                f"({self.cap / 2**30:.1f} GiB at the start), no swap")

    def cgroup(self, label: str = "run", cap_bytes: int | None = None) -> "Cgroup":
        """A new cgroup capped at `cap_bytes` (default: the cap given at detection)."""
        self._n += 1
        safe = "".join(c if c.isalnum() or c in "-_." else "_" for c in label)[:60]
        return Cgroup(self, os.path.join(self.parent, f"{STALE_PREFIX}{os.getpid()}-{self._n}-{safe}"),
                      self.cap if cap_bytes is None else int(cap_bytes))

    def kill_all(self) -> list[str]:
        """Kill and remove every cgroup this driver made that is still there (a driver leaving
        on an exception or a signal); the reasons for any that could not be removed."""
        errs = []
        for cg in list(self.live.values()):
            try:
                self.w.kill(cg.path)
            except (OSError, ContainmentError) as e:
                errs.append(f"{cg.path} not killed: {e}")
            if cg.proc is not None:
                cg._end_proc()
            cg._stop.set()
            err = cg._remove()
            if err:
                errs.append(err)
        return errs

    def sweep_stale(self) -> tuple[list[str], list[str]]:
        """Kill and remove the cgroups an earlier tune left under the parent (its driver gone,
        e.g. SIGKILLed): (removed, errors). Only this module's cgroups (STALE_PREFIX + pid)."""
        removed, errs = [], []
        try:
            names = os.listdir(self.parent)
        except OSError as e:
            return [], [f"{self.parent} not listed: {e}"]
        for name in sorted(names):
            m = re.match(rf"{re.escape(STALE_PREFIX)}(\d+)-", name)
            path = os.path.join(self.parent, name)
            if not m or not os.path.isdir(path) or pid_alive(int(m.group(1))):
                continue
            try:
                self.w.kill(path)
            except (OSError, ContainmentError) as e:
                errs.append(f"{path} not killed: {e}")
                continue
            err = _remove_path(self.w, path)
            (errs.append(err) if err else removed.append(path))
        return removed, errs


class Cgroup:
    """One capped cgroup: `popen` starts the command inside it; `close` (after the command
    has exited) reads what it used and whether the kernel killed it, then removes it."""

    def __init__(self, c: Containment, path: str, cap_bytes: int):
        self.c, self.path, self.cap = c, path, cap_bytes
        self.proc = None
        self.peak_sampled = 0
        self._stop = threading.Event()
        self._sampler = None
        self.result = None

    def _file(self, name):
        return os.path.join(self.path, name)

    def popen(self, argv, **kw) -> subprocess.Popen:
        """Start `argv` in this cgroup. `kw` go to Popen; stdin is always a pipe (the start
        line goes there first), so a caller that wants to talk to the child keeps
        `proc.stdin` (text mode when `kw` asks for it)."""
        self.c.w.mkdir(self.path)
        self.c.live[self.path] = self
        try:
            self.c.w.write(self._file("memory.max"), str(self.cap))
            if os.path.exists(self._file("memory.swap.max")):
                self.c.w.write(self._file("memory.swap.max"), "0")
            if os.path.exists(self._file("memory.oom.group")):
                self.c.w.write(self._file("memory.oom.group"), "1")
            kw = {**kw, "stdin": subprocess.PIPE}
            self.proc = subprocess.Popen(["sh", "-c", WAIT_SH, "sh", *argv], **kw)
            try:
                self.c.w.write(self._file("cgroup.procs"), str(self.proc.pid))
                where = _read(f"/proc/{self.proc.pid}/cgroup") or ""
                rel = "/" + os.path.relpath(self.path, CGROUP_ROOT)
                if self.path.startswith(CGROUP_ROOT) and not any(
                        line.split(":", 2)[-1].strip() == rel for line in where.splitlines()):
                    raise ContainmentError(f"pid {self.proc.pid} is not in {self.path} after "
                                           f"the move ({where.strip()!r})")
            except BaseException:   # also an interrupt or SIGTERM-exit mid-move
                self._end_proc()
                raise
            self.proc.stdin.write("go\n" if kw.get("text") or kw.get("universal_newlines")
                                  else b"go\n")
            self.proc.stdin.flush()
        except BaseException:
            if self.proc is not None:
                self._end_proc()
            self._remove()
            raise
        self._sampler = threading.Thread(target=self._sample, daemon=True)
        self._sampler.start()
        return self.proc

    def _end_proc(self):
        """Kill the top process if it still runs, close our end of its stdin (a shell still
        waiting for the start line then reads end-of-file), and reap it, waiting a bounded
        time."""
        p = self.proc
        if p.poll() is None:
            try:
                p.kill()
            except ProcessLookupError:
                pass
        if p.stdin is not None and not p.stdin.closed:
            try:
                p.stdin.close()
            except OSError:
                pass
        try:
            p.wait(timeout=EMPTY_TIMEOUT_S)
        except subprocess.TimeoutExpired:
            pass

    def _sample(self):
        """memory.current sampled, for kernels without memory.peak."""
        while not self._stop.wait(0.2):
            v = _read(self._file("memory.current"))
            if v and v.strip().isdigit():
                self.peak_sampled = max(self.peak_sampled, int(v))

    def close(self) -> dict:
        """After the command: {peak_bytes, oom_killed, oom_kills, cap_bytes}; the cgroup
        removed (a warning in `remove_error` when it could not be). A command still running
        (the driver interrupted while waiting on it) is killed first."""
        if self.result is not None:
            return self.result
        # always kill what is left in the cgroup (e.g. readers outliving their setting), so
        # nothing overlaps the next setting; then the top process itself, which may not have
        # been moved in yet (an interrupt mid-start) and waits on its stdin
        try:
            self.c.w.kill(self.path)
        except (OSError, ContainmentError):
            pass
        if self.proc is not None:
            self._end_proc()
        self._stop.set()
        if self._sampler is not None:
            self._sampler.join(timeout=2)
        peak = _read(self._file("memory.peak"))
        ev = events(_read(self._file("memory.events")))
        kills = ev.get("oom_kill", 0) + ev.get("oom_group_kill", 0)
        self.result = {"peak_bytes": int(peak) if peak and peak.strip().isdigit()
                       else (self.peak_sampled or None),
                       "oom_killed": kills > 0, "oom_kills": kills, "cap_bytes": self.cap,
                       "max_events": ev.get("max", 0)}
        err = self._remove()
        if err:
            self.result["remove_error"] = err
        return self.result

    def _remove(self):
        """Remove the cgroup once its processes are gone (a killed one takes a moment)."""
        err = _remove_path(self.c.w, self.path)
        if err is None:
            self.c.live.pop(self.path, None)
        return err


def detect(cap_bytes: int | None, parent: str | None = None, run=subprocess.run):
    """(Containment, None) when capped cgroups work here, else (None, why). Checks cgroup v2
    with the memory controller enabled below `parent` (default $BENCH_TUNE_CGROUP_PARENT, else
    the cgroup root), a way to write there (directly, else `sudo -n`), then probes: a capped
    cgroup made, a process moved into it, the cgroup removed."""
    parent = parent or os.environ.get(PARENT_ENV) or CGROUP_ROOT
    if cap_bytes is None:
        return None, "no /proc/meminfo to size the cap from"
    if not os.path.exists(os.path.join(parent, "cgroup.controllers")):
        return None, f"no cgroup v2 at {parent}"
    sub = (_read(os.path.join(parent, "cgroup.subtree_control")) or "").split()
    if "memory" not in sub:
        return None, (f"the memory controller is not enabled for cgroups under {parent} "
                      f"(cgroup.subtree_control: {' '.join(sub) or 'empty'})")
    if os.access(parent, os.W_OK):
        sudo = False
    else:
        r = run(["sudo", "-n", "true"], capture_output=True, text=True)
        if r.returncode != 0:
            return None, (f"{parent} is not writable and `sudo -n` is refused "
                          f"({(r.stderr or '').strip()[:120]})")
        sudo = True
    c = Containment(parent, cap_bytes, sudo, run)
    try:
        cg = c.cgroup("probe")
        p = cg.popen(["true"])
        p.wait(timeout=30)
        res = cg.close()
        if p.returncode != 0:
            return None, f"probe: a contained `true` exited {p.returncode}"
        if res.get("remove_error"):
            return None, f"probe: {res['remove_error']}"
    except Exception as e:  # noqa: BLE001  any failure means: not available here
        return None, f"probe failed: {type(e).__name__}: {e}"
    return c, None
