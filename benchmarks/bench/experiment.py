"""Experiment configuration schema and validation.

Unknown keys are rejected. Experiments define what to measure;
timing.py and leg.py control execution and timing.

Top-level fields:

  name          str: results directory (results/<name>/).
  modality      dense | sparse | multivector | filtered
  corpus        {path, column, recursive: false, region: null}
                Local or S3 path; local paths are relative to the repo root.
  queries       {path, column, nq: null}
                null uses the harness's default query count.
  search        {k, metric}
                metric: ip | cosine (higher scores are better).
  io            {files_in_flight, gets, part_mib, read_mode, range_scope,
                 window_per_reader, read_ahead, rust_fetch_multivector, chosen_from}
                Shared I/O settings, with per-system overrides.
                chosen_from identifies the source I/O sweep.
                files_in_flight: concurrent downloads (--workers / io_workers).
                window_per_reader (default 1): harness slots per reader;
                prefetch = window_per_reader * files_in_flight.
                nova-bf uses a fixed window of 2 * io_workers.
                read_ahead: auto | on | off (default auto). Applied to all
                systems and I/O tuning through NOVA_BF_IO_READ_AHEAD,
                overriding nova-bf's config. Column overlap is always auto.
                Experiment-level only; sweepable.
                rust_fetch_multivector: on | off (default on). Applied to all
                systems and I/O tuning through NOVA_BF_RUST_FETCH_MULTIVECTOR,
                overriding nova-bf's config, so every system reads multivector
                columns through rust_fetch's native decoder or none does.
                Experiment-level only; not sweepable.
  threads       int: required OMP thread count (0 = all usable CPUs).
  copies        {h2d, h2d_overlap, d2h, d2h_overlap}
                GPU transfers default to pinned and overlapped.
                System settings override experiment settings and defaults.
                Not applicable to CPU references (cpu, masked).
  filter        {config}: nova-bf filter configuration (filtered only).
  searches      [{name, systems, filter_search}]
                Searches, participating systems, and initial execution order.
  search_name   str: default name when searches is omitted.
  systems       {name: preset | {system, preset, knobs..., io, chosen_from,
                                 per_search}}
                System configurations with optional I/O overrides.
                per_search: {SEARCH: {io, filter_threads, chosen_from}}
                Overrides system settings for individual searches.
                filter_threads applies only to filtered search.
                nova-bf I/O overrides require corresponding ${NOVABF_*}
                variables in its config.
  novabf_output str: nova-bf output directory or S3 prefix.
  e2e           {system, keep_cache: false, tiebreak}
                Cold end-to-end nova-bf run.
                tiebreak: {mode: ordinal | id, field}
                ID-based ties use the specified corpus field.
  protocol      {rounds: 3, e2e_only: false}
                e2e_only: true runs only the cold e2e leg (needs an `e2e:`
                block): no warm rounds, so no medians and no e2e-vs-round-1
                comparison (`bench run --e2e-only`, `bench launch --e2e-only`).
  checks        {mode: light, exact_scan: false, queries: 1000,
                 light_ulps: 128, expect_inexact: [system, ...]}
                Verification modes (bench/verify/check.py):
                  light: compare reported scores without corpus reads.
                  disputed: rescore disputed rows in float64 and check filters.
                  exhaustive: additionally verify every rank against float64.
                exact_scan: true is equivalent to mode: exhaustive.
                queries: exhaustive query sample size (seed 0), or "all".
                light_ulps: FP32 score tolerance relative to each query's
                largest absolute score (light mode only).
                expect_inexact: systems or glob patterns exempt from
                verification failures but still evaluated and reported.
  prep          Data preparation for bench launch:
                  stage: files to copy or transform.
                  queries: {script, args}
                  queries_src: optional query source URI.

Sweep-only fields: base, sweep, subset.

Paths expand ~ and ${READ}/${WRITE} at execution (bench/paths.py).
Keep private S3 prefixes in experiments/local_paths.env.
Values containing "TODO" pass validation but cannot be executed.
"""


from __future__ import annotations

import copy
import itertools
import json
import os

from bench.systems import base as systems_base

MODALITIES = ("dense", "sparse", "multivector", "filtered")
METRICS = ("ip", "cosine")


# every GPU harness system copies through pinned buffers, overlapped with the search, both ways
COPIES_DEFAULT = {"h2d": "pinned", "h2d_overlap": True, "d2h": "pinned", "d2h_overlap": True}


class ExperimentError(ValueError):
    """An invalid experiment or sweep file."""
    pass


# section -> (required sub-keys, allowed sub-keys)
SECTIONS = {
    "corpus": ({"path", "column"}, {"path", "column", "recursive", "region"}),
    "queries": ({"path", "column"}, {"path", "column", "nq"}),
    "search": ({"k", "metric"}, {"k", "metric"}),
    "io": ({"files_in_flight", "gets", "part_mib"},
           {"files_in_flight", "gets", "part_mib", "read_mode", "range_scope", "window_per_reader",
            "read_ahead", "rust_fetch_multivector", "chosen_from"}),
    "copies": (set(), {"h2d", "h2d_overlap", "d2h", "d2h_overlap"}),
    "filter": ({"config"}, {"config"}),
    "protocol": (set(), {"rounds", "e2e_only"}),
    "checks": (set(), {"mode", "exact_scan", "queries", "light_ulps", "expect_inexact"}),
    "e2e": ({"system"}, {"system", "keep_cache", "tiebreak"}),
    "subset": ({"files"}, {"files"}),
    "prep": (set(), {"stage", "queries", "queries_src"}),
}
TOP = {"name", "modality", "corpus", "queries", "search", "io", "threads", "copies", "filter",
       "searches", "search_name", "systems", "novabf_output", "e2e", "protocol", "checks",
       "base", "sweep", "subset", "prep"}
REQUIRED = ("name", "modality", "corpus", "queries", "search", "systems")


def _section(doc, key, where):
    if key not in doc:
        return
    v = doc[key]
    req, allowed = SECTIONS[key]
    if not isinstance(v, dict):
        raise ExperimentError(f"{where}{key}: a mapping, not {v!r}")
    unknown = set(v) - allowed
    if unknown:
        raise ExperimentError(f"{where}{key}: unknown key(s) {sorted(unknown)} (allowed: {sorted(allowed)})")
    missing = req - set(v)
    if missing:
        raise ExperimentError(f"{where}{key}: missing {sorted(missing)}")


def _int(v, where, lo=1):
    if isinstance(v, bool) or not isinstance(v, int) or v < lo:
        raise ExperimentError(f"{where}: an integer >= {lo}, not {v!r}")
    return v


COPY_SPEC = systems_base.SystemSpec("copies", "harness", None, (), systems_base.COPY_KNOBS)


def leg_copies(copies: dict, sysr: dict) -> dict:
    """The copy knobs a harness system runs with: the experiment's `copies` (defaults filled)
    under the system's own copy knobs. A CPU reference (cpu, masked) does no host<->GPU copy:
    it gets only what it sets itself (validate refuses pinned / overlap there)."""
    own = {k: v for k, v in sysr["knobs"].items() if k in systems_base.COPY_KNOBS}
    if systems_base.SYSTEMS[sysr["system"]].backend in systems_base.HOST_BACKENDS:
        return own
    return {**copies, **own}


def copies_problem(copies: dict, sysr: dict) -> str | None:
    """Why a system's resolved copy modes cannot run (the harness would refuse them), or None."""
    if sysr["kind"] != "harness":
        return None
    c = leg_copies(copies, sysr)
    if systems_base.SYSTEMS[sysr["system"]].backend in systems_base.HOST_BACKENDS:
        if c.get("h2d") == "pinned" or c.get("d2h") == "pinned" or c.get("h2d_overlap") \
                or c.get("d2h_overlap"):
            return "a CPU reference has no host<->GPU copies: no pinned / overlapped copy knobs"
        return None
    for side in ("h2d", "d2h"):
        if c.get(f"{side}_overlap") and c.get(side) != "pinned":
            return f"{side}_overlap: true needs {side}: pinned (set {side}_overlap: false with {side}: pageable)"
    return None


def validate(doc: dict, where: str = "") -> dict:
    """Check a merged experiment (base applied) and return its normalised form: defaults
    filled, systems resolved, `searches` explicit. Raises ExperimentError."""
    if not isinstance(doc, dict):
        raise ExperimentError(f"{where}an experiment is a mapping")
    unknown = set(doc) - TOP
    if unknown:
        raise ExperimentError(f"{where}unknown top-level key(s) {sorted(unknown)} (allowed: {sorted(TOP)})")
    for k in REQUIRED:
        if k not in doc:
            raise ExperimentError(f"{where}missing `{k}`")
    for k in SECTIONS:
        _section(doc, k, where)
    e = copy.deepcopy(doc)
    if not isinstance(e["name"], str) or not e["name"] or "/" in e["name"]:
        raise ExperimentError(f"{where}name: a plain string, not {e['name']!r}")
    if e["modality"] not in MODALITIES:
        raise ExperimentError(f"{where}modality: one of {MODALITIES}, not {e['modality']!r}")
    e["corpus"].setdefault("recursive", False)
    e["corpus"].setdefault("region", None)
    e["queries"].setdefault("nq", None)
    if e["queries"]["nq"] is not None and not _is_todo(e["queries"]["nq"]):
        _int(e["queries"]["nq"], f"{where}queries.nq")
    _int(e["search"]["k"], f"{where}search.k")
    if e["search"]["metric"] not in METRICS:
        raise ExperimentError(f"{where}search.metric: one of {METRICS}")
    if "io" in e:
        for k in ("files_in_flight", "gets", "part_mib"):
            if not _is_todo(e["io"][k]):      # a TODO placeholder: refused by `bench run`
                _int(e["io"][k], f"{where}io.{k}")
        e["io"].setdefault("read_mode", "native")
        e["io"].setdefault("range_scope", "total")
        e["io"].setdefault("window_per_reader", 1)
        if not _is_todo(e["io"]["window_per_reader"]):
            _int(e["io"]["window_per_reader"], f"{where}io.window_per_reader")
        if "read_ahead" in e["io"] and not _is_todo(e["io"]["read_ahead"]):
            try:
                e["io"]["read_ahead"] = systems_base.check_read_ahead(e["io"]["read_ahead"],
                                                                      f"{where}io.read_ahead")
            except systems_base.SystemError_ as exc:
                raise ExperimentError(str(exc)) from None
        if "rust_fetch_multivector" in e["io"]:
            try:
                e["io"]["rust_fetch_multivector"] = systems_base.check_rust_fetch_multivector(
                    e["io"]["rust_fetch_multivector"], f"{where}io.rust_fetch_multivector")
            except systems_base.SystemError_ as exc:
                raise ExperimentError(str(exc)) from None
    else:
        e["io"] = None
    # required: SkyPilot sets OMP_NUM_THREADS=1, and only this value resets the baselines' CPU
    # thread pools (nova-bf sizes its own), so a missing value would starve the baselines.
    # 0 = auto: every leg uses the machine's usable CPU count (timing.omp_threads).
    if "threads" not in e:
        raise ExperimentError(f"{where}threads: required (CPU threads for every system, "
                              "e.g. 32, or 0 for the usable CPU count)")
    _int(e["threads"], f"{where}threads", lo=0)
    e["copies"] = {**COPIES_DEFAULT, **e.get("copies", {})}
    for k, v in e["copies"].items():
        try:
            systems_base.check_knob(COPY_SPEC, k, v, where=f"{where}copies.{k}")
        except systems_base.SystemError_ as exc:
            raise ExperimentError(str(exc)) from None
    e.setdefault("protocol", {})
    e["protocol"].setdefault("rounds", 3)
    _int(e["protocol"]["rounds"], f"{where}protocol.rounds")
    if not isinstance(e["protocol"].get("e2e_only", False), bool):
        raise ExperimentError(f"{where}protocol.e2e_only: true / false, not "
                              f"{e['protocol']['e2e_only']!r}")
    if e["protocol"].get("e2e_only") is False:
        # false is the default and is not written out, so an experiment that does not set it
        # resolves to an experiment.json (and hash) without the key
        del e["protocol"]["e2e_only"]
    e.setdefault("checks", {})
    if not isinstance(e["checks"].get("exact_scan", False), bool):
        raise ExperimentError(f"{where}checks.exact_scan: true / false")
    cm = e["checks"].get("mode")
    if cm is not None and cm not in ("light", "disputed", "exhaustive"):
        raise ExperimentError(f"{where}checks.mode: light | disputed | exhaustive, not {cm!r}")
    if e["checks"].get("exact_scan") and cm not in (None, "exhaustive"):
        raise ExperimentError(f"{where}checks.exact_scan: true means checks.mode: exhaustive, "
                              f"not {cm!r}")
    lu = e["checks"].get("light_ulps")
    if lu is not None and (isinstance(lu, bool) or not isinstance(lu, (int, float)) or not lu > 0):
        raise ExperimentError(f"{where}checks.light_ulps: a positive number, not {lu!r}")
    ei = e["checks"].get("expect_inexact")
    if ei is not None and not (isinstance(ei, list) and all(isinstance(x, str) for x in ei)):
        raise ExperimentError(f"{where}checks.expect_inexact: a list of system names / patterns (or unset)")
    cq = e["checks"].get("queries", 1000)
    if cq != "all" and (isinstance(cq, bool) or not isinstance(cq, int) or cq < 1):
        raise ExperimentError(f"{where}checks.queries: a positive integer or \"all\", not {cq!r}")
    e.setdefault("novabf_output", None)
    if e["modality"] == "filtered" and "filter" not in e:
        raise ExperimentError(f"{where}a filtered experiment needs `filter: {{config: ...}}`")
    if e["modality"] != "filtered" and "filter" in e:
        raise ExperimentError(f"{where}`filter` is for modality filtered only")

    # systems
    if not isinstance(e["systems"], dict) or not e["systems"]:
        raise ExperimentError(f"{where}systems: a non-empty mapping")
    resolved = {}
    for name, entry in e["systems"].items():
        if not isinstance(name, str) or "__" in name or "/" in name:
            raise ExperimentError(f"{where}systems: bad name {name!r} (no '__' or '/')")
        try:
            r = systems_base.resolve(name, entry)
        except systems_base.SystemError_ as exc:
            raise ExperimentError(f"{where}{exc}") from None
        spec = systems_base.SYSTEMS[r["system"]]
        if e["modality"] not in spec.modalities:
            raise ExperimentError(f"{where}systems.{name}: {r['system']} does not run "
                                  f"{e['modality']} (it runs {list(spec.modalities)})")
        problem = copies_problem(e["copies"], r)
        if problem:
            raise ExperimentError(f"{where}systems.{name}: {problem}")
        resolved[name] = r
    e["systems"] = resolved

    # searches
    if "searches" in e:
        if "search_name" in e:
            raise ExperimentError(f"{where}`searches` and `search_name` are exclusive")
        ss = e["searches"]
        if not isinstance(ss, list) or not ss:
            raise ExperimentError(f"{where}searches: a non-empty list")
        names = set()
        for i, s in enumerate(ss):
            if not isinstance(s, dict) or set(s) - {"name", "systems", "filter_search"} \
                    or {"name", "systems"} - set(s):
                raise ExperimentError(f"{where}searches[{i}]: {{name, systems, filter_search}}")
            if s["name"] in names or "__" in s["name"]:
                raise ExperimentError(f"{where}searches[{i}]: duplicate or bad name {s['name']!r}")
            names.add(s["name"])
            for sy in s["systems"]:
                if sy not in resolved:
                    raise ExperimentError(f"{where}searches[{i}].systems: {sy!r} not in systems")
            if len(set(s["systems"])) != len(s["systems"]):
                raise ExperimentError(f"{where}searches[{i}].systems: a system twice")
            s.setdefault("filter_search", s["name"] if e["modality"] == "filtered" else None)
    else:
        sn = e.pop("search_name", None) or e["name"]
        e["searches"] = [{"name": sn, "systems": list(resolved),
                          "filter_search": None}]
        if e["modality"] == "filtered":
            raise ExperimentError(f"{where}a filtered experiment lists its `searches` "
                                  "(each names the filter search)")
    e.pop("search_name", None)
    _check_per_search(e, where)
    used = {sy for s in e["searches"] for sy in s["systems"]}
    unused = set(resolved) - used - ({e["e2e"]["system"]} if "e2e" in e else set())
    if unused:
        raise ExperimentError(f"{where}systems {sorted(unused)} are in no search")
    if "e2e" in e:
        if e["e2e"]["system"] not in resolved or resolved[e["e2e"]["system"]]["kind"] != "novabf":
            raise ExperimentError(f"{where}e2e.system: a nova-bf system of this experiment")
        e["e2e"].setdefault("keep_cache", False)
        tb = e["e2e"].setdefault("tiebreak", {"mode": "ordinal"})
        if not isinstance(tb, dict) or tb.get("mode") not in ("ordinal", "id") \
                or set(tb) - {"mode", "field"} or (tb["mode"] == "id") != bool(tb.get("field")):
            raise ExperimentError(f"{where}e2e.tiebreak: {{mode: ordinal}} or "
                                  "{mode: id, field: <corpus column>}")
    else:
        e["e2e"] = None
    if e["protocol"].get("e2e_only") and not e["e2e"]:
        raise ExperimentError(f"{where}protocol.e2e_only: true runs only the e2e leg, and this "
                              "experiment has no `e2e:` block")
    if "subset" in e:
        _int(e["subset"]["files"], f"{where}subset.files")
    else:
        e["subset"] = None
    e["prep"] = _prep(e.get("prep") or {}, f"{where}prep")
    return e


def _check_per_search(e: dict, where: str) -> None:
    """Each system's `per_search` overrides (bench/systems/base.py check_per_search checked
    their shape): every entry names a search the system runs in, filter_threads only in a
    filtered experiment, and every io key reaches the leg (no system knob or nova-bf param
    overrides it, and a nova-bf config takes it from ${NOVABF_*})."""
    runs_in = {s["name"]: set(s["systems"]) for s in e["searches"]}
    for name, r in e["systems"].items():
        spec = systems_base.SYSTEMS[r["system"]]
        for sname, o in (r.get("per_search") or {}).items():
            w = f"{where}systems.{name}.per_search.{sname}"
            if sname not in runs_in:
                raise ExperimentError(f"{w}: no search named {sname!r} (searches: "
                                      f"{list(runs_in)})")
            if name not in runs_in[sname]:
                raise ExperimentError(f"{w}: {name} does not run in search {sname!r}")
            if "filter_threads" in o and e["modality"] != "filtered":
                raise ExperimentError(f"{w}.filter_threads: for a filtered experiment only")
            for ik in (o.get("io") or {}):
                why = novabf_io_unreachable(spec, r, ik) or io_shadow(spec, r, ik, {})
                if why:
                    raise ExperimentError(f"{w}.io.{ik}: "
                                          + (why if why.startswith("does not reach")
                                             else f"is {why}"))


def system_for_search(sysr: dict, search_name: str | None) -> dict:
    """The system as its legs in search `search_name` run it: its `per_search` entry for that
    search, if any, laid over it (io keys over the system's io, filter_threads over its knobs,
    chosen_from replacing its own). The result has no `per_search`; with no entry (or no
    search, e.g. the e2e leg) it is the system unchanged but for that."""
    ps = sysr.get("per_search") or {}
    out = {k: v for k, v in sysr.items() if k != "per_search"}
    o = ps.get(search_name) if search_name is not None else None
    if not o:
        return out
    out["knobs"] = {**sysr["knobs"],
                    **{k: o[k] for k in systems_base.PER_SEARCH_KNOBS if k in o}}
    if o.get("io"):
        out["io"] = {**(sysr.get("io") or {}), **o["io"]}
    if o.get("chosen_from"):
        out["chosen_from"] = o["chosen_from"]
    return out


PREP_HOW = {"copy": set(), "filtered_queries": {"drop_columns"}}


def _prep(p: dict, where: str) -> dict:
    out = {"stage": [], "queries": None, "queries_src": None}
    for i, d in enumerate(p.get("stage") or []):
        w = f"{where}.stage[{i}]"
        if not isinstance(d, dict) or {"key", "path", "source", "how"} - set(d):
            raise ExperimentError(f"{w}: {{key, path, source, how, ...}}")
        if d["how"] not in PREP_HOW:
            raise ExperimentError(f"{w}.how: one of {sorted(PREP_HOW)}")
        extra = set(d) - {"key", "path", "source", "how"} - PREP_HOW[d["how"]]
        if extra or PREP_HOW[d["how"]] - set(d):
            raise ExperimentError(f"{w}: {d['how']} takes {sorted(PREP_HOW[d['how']])}")
        out["stage"].append(dict(d))
    if p.get("queries") is not None:
        q = p["queries"]
        if not isinstance(q, dict) or set(q) != {"script", "args"} or not isinstance(q["args"], list):
            raise ExperimentError(f"{where}.queries: {{script, args: [...]}}")
        out["queries"] = {"script": q["script"], "args": [str(x) for x in q["args"]]}
    if p.get("queries_src") is not None:
        if not isinstance(p["queries_src"], str):
            raise ExperimentError(f"{where}.queries_src: a URI or null")
        out["queries_src"] = p["queries_src"]
    return out


def _is_todo(v) -> bool:
    """True for a placeholder value (a string containing TODO)."""
    return isinstance(v, str) and "TODO" in v


def placeholders(e: dict) -> list[str]:
    """Every value that still says TODO (dotted paths)."""
    out = []

    def walk(v, p):
        if isinstance(v, dict):
            for k, x in v.items():
                walk(x, f"{p}.{k}" if p else str(k))
        elif isinstance(v, list):
            for i, x in enumerate(v):
                walk(x, f"{p}[{i}]")
        elif _is_todo(v):
            out.append(f"{p} = {v!r}")
    # look everywhere in the resolved experiment (system knobs, novabf_output, checks, filter,
    # prep, ...), except the bookkeeping keys (_file, _base)
    walk({k: v for k, v in e.items() if not str(k).startswith("_")}, "")
    # an `io:` TODO that every leg overrides (each system's own or sweep io, or its per-search
    # io in every search it runs) is never used, so it is not one
    syss = {n: s for n, s in (e.get("systems") or {}).items() if isinstance(s, dict)}
    legs = [(s, None) for s in syss.values()]
    if all(isinstance(x, dict) for x in e.get("searches") or []) and e.get("searches"):
        legs = [(syss[n], x.get("name")) for x in e["searches"] for n in x.get("systems") or []
                if n in syss] or legs
        e2e = (e.get("e2e") or {}).get("system") if isinstance(e.get("e2e"), dict) else None
        if e2e in syss:
            legs.append((syss[e2e], None))     # the cold e2e leg runs with no search's overrides

    def leg_io_keys(s, search):
        ps = ((s.get("per_search") or {}).get(search) or {}) if search is not None else {}
        return {**(s.get("io") or {}), **(ps.get("io") or {})}
    covered = {f"io.{k}" for k in systems_base.SWEEP_IO_KEYS
               if legs and all(k in leg_io_keys(s, search) for s, search in legs)}
    return [p for p in out if p.split(" = ")[0] not in covered]


# ---------------------------------------------------------------------------------------------
# files: `base:` inheritance, sweeps
# ---------------------------------------------------------------------------------------------
def _read_yaml(path):
    """A YAML file that must hold a mapping."""
    import yaml
    with open(path) as f:
        doc = yaml.safe_load(f)
    if not isinstance(doc, dict):
        raise ExperimentError(f"{path}: not a mapping")
    return doc


def _merge(base: dict, over: dict) -> dict:
    """Override merge: mappings merge key by key, anything else is replaced. `systems` and
    `searches` are replaced whole when the overriding file gives them."""
    out = copy.deepcopy(base)
    for k, v in over.items():
        if k in ("systems", "searches") or not isinstance(v, dict) or not isinstance(out.get(k), dict):
            out[k] = copy.deepcopy(v)
        else:
            out[k] = _merge(out[k], v)
    return out


def _abs_paths(doc: dict, here: str) -> dict:
    """Resolve the file references (nova-bf configs, the filter config) against the experiment
    file's directory. Data paths (corpus, queries) are left alone: they are relative to the
    leg's cwd."""
    d = copy.deepcopy(doc)
    for name, entry in (d.get("systems") or {}).items():
        if isinstance(entry, dict) and isinstance(entry.get("config"), str):
            entry["config"] = os.path.normpath(os.path.join(here, entry["config"]))
    if isinstance(d.get("filter"), dict) and isinstance(d["filter"].get("config"), str):
        d["filter"]["config"] = os.path.normpath(os.path.join(here, d["filter"]["config"]))
    return d


def load_raw(path: str, _seen=None) -> dict:
    """The file with its `base:` chain applied (file references made absolute), unvalidated.
    The sweep keys stay in the result."""
    path = os.path.abspath(path)
    _seen = _seen or []
    if path in _seen:
        raise ExperimentError(f"{path}: base: cycle {_seen}")
    doc = _abs_paths(_read_yaml(path), os.path.dirname(path))
    b = doc.pop("base", None)
    if b is not None:
        if not isinstance(b, str):
            raise ExperimentError(f"{path}: base: a relative path")
        parent = load_raw(os.path.join(os.path.dirname(path), b), _seen + [path])
        parent.pop("sweep", None)
        parent.pop("subset", None)
        doc = _merge(parent, doc)
        doc["_base"] = parent.get("_base", []) + [os.path.normpath(os.path.join(os.path.dirname(path), b))]
    return doc


EXPERIMENTS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "experiments")
# experiment folders by modality; novabf/ holds nova-bf configs, sweeps/ tuning grids
EXPERIMENT_FOLDERS = ("dense", "sparse", "multivector", "filtered")


def experiment_files() -> list[str]:
    """Every experiment file (absolute paths, sorted): experiments/<folder>/*.yaml."""
    import glob
    return sorted(p for d in EXPERIMENT_FOLDERS
                  for p in glob.glob(os.path.join(EXPERIMENTS_DIR, d, "*.yaml")))


def path_of(name: str) -> str:
    """The experiment file under EXPERIMENTS_DIR whose `name:` is ``name`` (an absolute path,
    so a caller never has to guess which root it is relative to)."""
    import yaml
    for p in experiment_files():
        with open(p) as f:
            if (yaml.safe_load(f) or {}).get("name") == name:
                return p
    raise ExperimentError(f"no experiment named {name!r} under {EXPERIMENTS_DIR}")


def load(path: str) -> dict:
    """An experiment file (not a sweep): validated. A file with `sweep:` is refused here."""
    raw = load_raw(path)
    if "sweep" in raw:
        raise ExperimentError(f"{path}: a sweep file (has `sweep:`): use `bench sweep`")
    return finish(raw, path)


def finish(raw: dict, path: str) -> dict:
    """Validate a raw experiment and record its file and base chain (_file, _base)."""
    raw = dict(raw)
    bases = raw.pop("_base", [])
    sweep = raw.pop("_sweep", False)
    e = validate(raw, where=f"{os.path.basename(path)}: ")
    if not sweep:
        # the GPU-memory guard is switched off by memory sweeps only: a run (or a tune) that
        # skips it could report a point the guard would have refused
        off = [n for n, sy in e["systems"].items() if sy["knobs"].get("gpu_memory_guard") == "off"]
        if off:
            raise ExperimentError(f"{path}: systems {off}: gpu_memory_guard: off is for "
                                  "`bench sweep` only (a memory sweep, where the library "
                                  "decides whether a point fits); remove it from this experiment")
    e["_file"] = os.path.abspath(path)
    e["_base"] = bases
    from bench import paths
    paths.use(e)          # its ${READ} / ${WRITE} resolve from its own section
    return e


# ---- sweeps ---------------------------------------------------------------------------------
SWEEP_KEYS = {"system", "grid", "searches"}   # searches: the entry's variants run only there
SWEEP_ROUNDS_DEFAULT = 1   # a sweep: one warm run per variant


def _inherited_for_mode(spec, entry: dict, grid_knobs: dict) -> dict:
    """The base entry a grid point starts from, without the knobs the point's mode does not take
    (systems/base.py mode_only): e.g. a base SPARe line's batched-mode budget is left out of a
    released-mode variant. Knobs the grid itself sets are kept, so the harness still refuses a
    grid that pairs a mode with a knob it does not take."""
    if spec.mode_knob is None:
        return entry
    mode = grid_knobs.get(spec.mode_knob, entry.get(spec.mode_knob,
                          spec.presets[entry.get("preset", "stock")].get(spec.mode_knob)))
    if mode is None:
        return entry
    return {k: v for k, v in entry.items()
            if k not in spec.mode_only or spec.mode_only[k](mode)}


def sweep_variants(raw: dict, path: str, keep_rounds: bool = False) -> tuple[dict, list[dict]]:
    """(the experiment that runs every variant, [variant descriptions]) of a sweep file.

    sweep: {system: NAME, grid: {knob: [values], ...}}, or a list of such entries (several
           systems, or one system over two grids). An entry without `grid` runs that base
           system unchanged at that position (e.g. nova-bf as a reference in the rotation). Each grid point is a copy of systems.<NAME> with the point's knobs set,
           named `<NAME>-<knob>-<value>[-<knob>-<value>...]`. Variants run in file order, each
           grid as itertools.product over its keys in file order; that list is round 1's
           order (timing.py rotates it). Knobs must be declared sweepable (systems/base.py).
           A grid key `io.<key>` (files_in_flight, gets, part_mib, read_mode, range_scope,
           window_per_reader, read_ahead)
           sets that `io:` value for the variant only, for any system and modality (nova-bf:
           only the keys its config takes from ${NOVABF_*}).
    The sweep runs on the same leg runner as a final run."""
    sw = raw.get("sweep")
    entries = sw if isinstance(sw, list) else [sw]
    base_systems = raw.get("systems") or {}
    systems, variants = {}, []
    for i, ent in enumerate(entries):
        if not isinstance(ent, dict) or set(ent) - SWEEP_KEYS or "system" not in ent:
            raise ExperimentError(f"{path}: sweep[{i}]: {{system[, grid]}}")
        name = ent["system"]
        if name not in base_systems:
            raise ExperimentError(f"{path}: sweep[{i}].system {name!r} not in the base's systems")
        only = ent.get("searches")
        if only is not None:   # e.g. FAISS (static filters only) on the static searches
            known = [x.get("name") for x in raw.get("searches") or []]
            if not isinstance(only, list) or not only or any(x not in known for x in only) \
                    or len(set(only)) != len(only):
                raise ExperimentError(f"{path}: sweep[{i}].searches: a non-empty list of distinct "
                                      f"base search names (the base's: {known})")
        r = systems_base.resolve(name, base_systems[name])
        spec = systems_base.SYSTEMS[r["system"]]
        if "grid" not in ent:
            if name in systems:
                raise ExperimentError(f"{path}: sweep[{i}]: {name} twice")
            systems[name] = _per_search_only(base_systems[name], only)
            variants.append({"variant": name, "base_system": name, "setting": {}, "included": True})
            if only is not None:
                variants[-1]["searches"] = list(only)
            continue
        grid = dict(ent["grid"]) if isinstance(ent["grid"], dict) else ent["grid"]
        # the overrides this entry keeps (only its searches'): the ones a grid key can collide with
        ps_kept = {s: o for s, o in (r.get("per_search") or {}).items()
                   if only is None or s in only}
        if not isinstance(grid, dict) or not grid:
            raise ExperimentError(f"{path}: sweep[{i}].grid: a non-empty mapping")
        for k, vals in grid.items():
            if k.startswith("io."):   # an io key: any system, any modality
                ik = k[3:]
                if ik not in systems_base.SWEEP_IO_KEYS:
                    raise ExperimentError(f"{path}: sweep[{i}].grid: {k!r}: io keys are "
                                          f"{sorted('io.' + x for x in systems_base.SWEEP_IO_KEYS)}")
                if not raw.get("io"):
                    raise ExperimentError(f"{path}: sweep[{i}].grid: {k!r} needs the base's `io:`")
                unreach = novabf_io_unreachable(spec, r, ik)
                if unreach:
                    raise ExperimentError(f"{path}: sweep[{i}].grid: {k!r} {unreach}")
                ps_set = [s for s, o in ps_kept.items() if ik in (o.get("io") or {})]
                if ps_set:
                    raise ExperimentError(
                        f"{path}: sweep[{i}].grid: {k!r} is shadowed by the system's per_search "
                        f"io.{ik} in {ps_set}: drop those to sweep it")
                shadow = io_shadow(spec, r, ik, grid)
                if shadow:   # the message says how much is shadowed
                    raise ExperimentError(f"{path}: sweep[{i}].grid: {k!r} is {shadow}")
                if not isinstance(vals, list) or not vals:
                    raise ExperimentError(f"{path}: sweep[{i}].grid.{k}: a non-empty list")
                if ik == "read_ahead":   # bare on / off reach here as true / false
                    try:
                        grid[k] = [systems_base.check_read_ahead(v, f"{path}: sweep[{i}].grid.{k}")
                                   for v in vals]
                    except systems_base.SystemError_ as exc:
                        raise ExperimentError(str(exc)) from None
                continue
            if k not in spec.knobs:
                raise ExperimentError(f"{path}: sweep[{i}].grid: {r['system']} has no knob {k!r}")
            if not spec.knobs[k].sweepable:
                raise ExperimentError(f"{path}: sweep[{i}].grid: knob {k!r} of {r['system']} "
                                      "is not sweepable (bench/systems/base.py)")
            ps_set = [s for s, o in ps_kept.items() if k in o]
            if ps_set:
                raise ExperimentError(f"{path}: sweep[{i}].grid: knob {k!r} is shadowed by the "
                                      f"system's per_search {k} in {ps_set}: drop those to "
                                      "sweep it")
            if not isinstance(vals, list) or not vals:
                raise ExperimentError(f"{path}: sweep[{i}].grid.{k}: a non-empty list")
        keys = list(grid)
        entry = base_systems[name]
        entry = {"preset": entry} if isinstance(entry, str) else dict(entry)
        entry.setdefault("system", name)
        entry.pop("chosen_from", None)
        for combo in itertools.product(*(grid[k] for k in keys)):
            setting = dict(zip(keys, combo))
            vname = name + "".join(f"-{k}-{_vstr(v)}" for k, v in setting.items())
            if vname in systems:
                raise ExperimentError(f"{path}: duplicate variant {vname}")
            knobs = {k: v for k, v in setting.items() if not k.startswith("io.")}
            io = {k[3:]: v for k, v in setting.items() if k.startswith("io.")}
            systems[vname] = _per_search_only(
                {**_inherited_for_mode(spec, entry, knobs), **knobs,
                 **({"sweep_io": io} if io else {})}, only)
            # an entry limited to some searches: the base's own values of the swept keys, so
            # `bench sweep --pick` can put the pick in those searches only
            base_values = {**{k: ((r.get("io") or {}).get(k[3:]) if k.startswith("io.")
                                  else (r.get("knobs") or {}).get(k)) for k in keys},
                           "chosen_from": r.get("chosen_from")}
            variants.append({"variant": vname, "base_system": name, "setting": setting,
                             **({"searches": list(only), "base_values": base_values}
                                if only is not None else {})})
    # the base system's full per_search, recorded with each variant: a variant keeps only its
    # searches' overrides, and `bench sweep --pick` must print the others back unchanged
    for v in variants:
        ps = systems_base.resolve(v["base_system"], base_systems[v["base_system"]]).get("per_search")
        if ps:
            v["base_per_search"] = ps
    exp = {k: v for k, v in raw.items() if k not in ("sweep", "searches", "systems", "search_name")}
    exp["systems"] = systems
    order = list(systems)
    if raw.get("searches"):
        # a multi-search base: every search runs every variant, except that a variant whose
        # entry names `searches` runs only in those
        only_in = {v["variant"]: v.get("searches") for v in variants}
        exp["searches"] = [{**{k: v for k, v in s.items() if k != "systems"},
                            "systems": [x for x in order
                                        if only_in.get(x) is None or s["name"] in only_in[x]]}
                           for s in raw["searches"]]
        empty = [s["name"] for s in exp["searches"] if not s["systems"]]
        if empty:
            raise ExperimentError(f"{path}: no variant runs in search(es) {empty}")
    elif any(v.get("searches") for v in variants):
        raise ExperimentError(f"{path}: sweep `searches:` needs a multi-search base")
    elif raw.get("search_name"):
        exp["search_name"] = raw["search_name"]
    if isinstance(exp.get("protocol"), dict) and exp["protocol"].get("e2e_only"):
        raise ExperimentError(f"{path}: protocol.e2e_only: a sweep runs warm rounds only (it has "
                              "no e2e leg)")
    exp.pop("e2e", None)
    exp["_sweep"] = True   # finish() allows sweep-only settings (gpu_memory_guard: off)
    own = _read_yaml(os.path.abspath(path)) if os.path.isfile(path) else {}
    # a sweep is one warm run per variant, unless the sweep file itself sets protocol.rounds
    # (the base's rounds are the paper run's, so they do not count) or keep_rounds is set
    if not keep_rounds and "rounds" not in ((own.get("protocol") or {}) if isinstance(own, dict) else {}):
        exp["protocol"] = {**(exp.get("protocol") or {}), "rounds": SWEEP_ROUNDS_DEFAULT}
    return exp, variants


def _per_search_only(entry, only):
    """A sweep entry's system with its `per_search` overrides kept for the searches it runs in
    (`only`, None = every search): an override for a search the variant skips is dropped, not
    refused."""
    if only is None or not isinstance(entry, dict) or not entry.get("per_search"):
        return entry
    ps = {k: v for k, v in entry["per_search"].items() if k in only}
    out = {k: v for k, v in entry.items() if k != "per_search"}
    return {**out, "per_search": ps} if ps else out


def novabf_io_unreachable(spec, r: dict, ik: str) -> str | None:
    """Why an io key set for a nova-bf system would not reach its legs, or None: the key has no
    nova-bf setting, or its config takes no ${NOVABF_*} variable for it. Harness systems: None."""
    if spec.kind != "novabf" or ik == "read_ahead":   # read_ahead: through the leg's env
        return None
    var = systems_base.SWEEP_IO_NOVABF_VAR.get(ik)
    cfg = r["knobs"].get("config")
    text = open(cfg).read() if cfg and os.path.isfile(cfg) else ""
    if var is None or "${" + var not in text:
        return ("does not reach nova-bf ("
                + ("no nova-bf setting" if var is None else f"its config has no ${{{var}}}") + ")")
    return None


# the harness knobs that override an io key in the leg's args (leg.harness_args:
# --read-mode / --prefetch / --workers take the knob's value over the io value)
HARNESS_IO_SHADOW = {"files_in_flight": ("prefetch", "workers"), "read_mode": ("read_mode",),
                     "window_per_reader": ("prefetch",)}


def io_shadow(spec, r: dict, ik: str, grid: dict) -> str | None:
    """What, if anything, overrides a swept `io.<ik>` in the leg the variant runs.

    Harness: a knob (the system's, a preset's, or the same grid's) that leg.harness_args uses
    in place of the io value. nova-bf: the merged config params (config file plus the `params`
    knob, as leg.novabf_config merges them) no longer referencing the io key's ${NOVABF_*}
    variable (e.g. params.io_workers / rust_fetch_*). Returns None, or the refusal text that
    follows "<key> is " ("shadowed by ..." / "partly shadowed by ...")."""
    if spec.kind != "novabf":
        # files_in_flight feeds two flags (--prefetch, --workers). Both pinned: every variant
        # runs the same value. One pinned: only the other flag would vary, a sweep of half
        # the setting. Both are refused, with a message that says which.
        flags = HARNESS_IO_SHADOW.get(ik, ())
        pins = {}
        for kn in flags:
            if kn in grid:
                pins[kn] = (f"the grid's own knob {kn!r} (--{kn.replace('_', '-')})",
                            f"--{kn.replace('_', '-')} is swept by the grid itself")
            elif kn in r["knobs"]:
                pins[kn] = (f"the system's knob {kn}={r['knobs'][kn]!r} (--{kn.replace('_', '-')})",
                            f"--{kn.replace('_', '-')} is fixed at {r['knobs'][kn]!r}")
        if not pins:
            return None
        by = " and ".join(p[0] for p in pins.values())
        if len(pins) == len(flags):
            return (f"shadowed by {by}: the variants would all run the same value (drop the "
                    "knob from the system, or sweep it instead)")
        free = [f"--{kn.replace('_', '-')}" for kn in flags if kn not in pins]
        names = " and ".join(f"--{kn.replace('_', '-')}" for kn in flags)
        return (f"partly shadowed by {by}: {'; '.join(p[1] for p in pins.values())}; only "
                f"{' and '.join(free)} would vary; set both {names} as knobs or neither")
    var = systems_base.SWEEP_IO_NOVABF_VAR.get(ik)
    cfg = r["knobs"].get("config")
    if var is None or not cfg or not os.path.isfile(cfg):
        return None
    c = _read_yaml(cfg)
    base = c.get("params") if isinstance(c.get("params"), dict) else {}
    knob = r["knobs"].get("params") or {}
    merged = {**base, **knob}
    ref = "${" + var
    used = [p for p, v in base.items() if isinstance(v, str) and ref in v]
    for p in used:
        if not (isinstance(merged.get(p), str) and ref in merged[p]):
            return (f"shadowed by the system's params.{p}={merged.get(p)!r} (merged over the "
                    f"config's {base[p]!r}): the variants would all run the same value (drop the "
                    "knob from the system, or sweep it instead)")
    return None


def _vstr(v) -> str:
    """A knob value as it appears in a variant name."""
    s = systems_base._fmt(v) if not isinstance(v, bool) else ("on" if v else "off")
    return s.replace("/", "_").replace(" ", "")


def load_sweep(path: str) -> tuple[dict, list[dict], dict]:
    """(validated experiment of the variants, the variants, the raw sweep section)."""
    raw = load_raw(path)
    if "sweep" not in raw:
        raise ExperimentError(f"{path}: no `sweep:` (not a sweep file)")
    sweep_raw = copy.deepcopy(raw["sweep"])
    exp_raw, variants = sweep_variants(raw, path)
    e = finish(exp_raw, path)
    return e, variants, sweep_raw


def dumps(e: dict) -> str:
    """The resolved experiment as the run dir's experiment.json text (private paths in
    their placeholder form)."""
    from bench import paths
    return json.dumps(paths.mask(e), indent=1, sort_keys=True)


def main(argv=None) -> int:
    """`python -m bench.experiment FILE --get KEY`: print one top-level value of the file with
    its `base:` chain applied (env/paper_run.sh asks for `modality`). Prints nothing and exits
    1 when the file is not an experiment or sweep file, or has no such key."""
    import argparse
    import sys
    ap = argparse.ArgumentParser(prog="python -m bench.experiment")
    ap.add_argument("file")
    ap.add_argument("--get", required=True)
    a = ap.parse_args(argv)
    try:
        v = load_raw(a.file).get(a.get)
    except (ExperimentError, OSError, ValueError) as exc:
        print(f"bench.experiment: {exc}", file=sys.stderr)
        return 1
    except Exception as exc:  # noqa: BLE001  a YAML error: not an experiment file
        print(f"bench.experiment: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    if v is None:
        return 1
    print(v if isinstance(v, str) else json.dumps(v))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
