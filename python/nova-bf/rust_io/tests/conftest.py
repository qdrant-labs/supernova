"""Name the rust_fetch build under test, so a run against a `pool-poison`
build (staging buffers handed out filled with 0xAA) is distinguishable from
a normal one: in the session header, and in the closing summary (which
`pytest -q` still prints)."""


def _build_line():
    try:
        import rust_fetch
        from rust_fetch import _rust_fetch
    except ImportError as e:
        return f"rust_fetch: not importable ({e})"
    poison = getattr(_rust_fetch, "_POOL_POISON", None)
    kind = {True: "pool-poison build", False: "normal build"}.get(poison, "build kind unknown")
    return f"rust_fetch: {kind}, {rust_fetch.__file__}"


def pytest_report_header(config):
    return _build_line()


def pytest_terminal_summary(terminalreporter, exitstatus, config):
    terminalreporter.write_line(_build_line())
