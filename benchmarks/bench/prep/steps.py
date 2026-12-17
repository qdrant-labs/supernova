"""Data preparation steps defined in an experiment's `prep:` section.

Local steps (prep.stage), run by `bench launch`:
  copy              copy a source file into the stage
  filtered_queries  copy queries, dropping specified columns

Node steps, run before the job command:
  queries           split dense queries and ground truth
  queries_src       copy a queries file to queries.path
  textscan          build the staged nova_textscan (always part of the build)

Cold-node launches (--no-prewarm --e2e-only) prepare queries locally and
stage the resulting file. The node only links it into place, avoiding
numpy and pyarrow imports before the cold run. Query values remain the
same, but Parquet bytes may differ because preparation uses the launcher's
Python environment. The file's SHA256 is recorded in launch.json.

All step parameters come from the YAML.
"""

from __future__ import annotations

import hashlib
import os
import shlex
import shutil

from bench import paths

CB = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
REPO = os.path.dirname(CB)
RES = "~/res"


class PrepError(RuntimeError):
    """A prep step refused (`bench launch` prints it and exits 2)."""
    pass


def _word(s: str, quote=lambda x: x) -> str:
    """A value as a shell word: a private-path placeholder is left for the node's shell to
    fill in (the run block reads local_paths.env first); anything else as before."""
    return paths.shell_word(s) if paths.refs(s) else quote(s)


def prep_source(p: str) -> str:
    """A prep.stage source: absolute, or relative to the repo root."""
    p = os.path.expanduser(p)
    return p if os.path.isabs(p) else os.path.normpath(os.path.join(REPO, p))


# ---------------------------------------------------------------------------------------------
# node steps
# ---------------------------------------------------------------------------------------------
def node_prep(exp: dict) -> list[str]:
    """The experiment's node-side data step as bash lines, from its `prep:` section. Runs before
    the launcher, with the paper env activated, in the task's run block ($W: this launch's own
    stage on the node). An arg naming a prep.stage `path:` is written as $W/<path>, the file
    this launch's stage ships, whatever the current directory is."""
    pr = exp.get("prep") or {}
    act = '( . $W/env/activate.sh && '
    if pr.get("queries"):   # dense: a bench/prep script splits queries and ground truth
        q = pr["queries"]
        staged = {d["path"] for d in pr.get("stage") or []}
        args = " ".join(f"$W/{x}" if x in staged else _word(x) for x in q["args"])
        return [f'log "STEP queries"',
                f'{act}python $W/{q["script"]} {args} ) '
                f'2>&1 | tee -a {RES}/progress.log']
    if exp["modality"] in ("sparse", "multivector") or pr.get("queries_src"):   # copy prep.queries_src to queries.path
        q = exp["queries"]["path"]
        src = pr.get("queries_src")
        if not src:
            return [f'log "queries: no QSRC, using {q} as is"']
        return [f'log "STEP queries"',
                f'{act}python -c "import sys,pyarrow.fs as f; fs,p=f.FileSystem.from_uri(sys.argv[1]); '
                f'open(sys.argv[2],\'wb\').write(fs.open_input_stream(p).read())" '
                f'{_word(src, shlex.quote)} {q} ) && log "queries: {src} -> {q}"']
    return []


def textscan_lines(exp: dict) -> list[str]:
    """A filtered experiment's build-step line that installs the staged nova_textscan, nova-bf's
    native text matcher (always: without it nova-bf would fall back to its slower Python path)."""
    if exp["modality"] == "filtered":
        return [f'( . $W/env/activate.sh && python -m pip install -q --no-deps --force-reinstall '
                f'./nova_textscan ) >> {RES}/textscan.log 2>&1 || {{ log "FAIL textscan (textscan.log)"; exit 1; }}']
    return []


# ---------------------------------------------------------------------------------------------
# the node's queries step, run on this machine for a cold-node launch
# ---------------------------------------------------------------------------------------------
PREPARED = "data/prepared"   # in the stage; a data/ dir, so it is not part of the code hash


def has_node_queries_step(exp: dict) -> bool:
    """True when node_prep would run a Python queries step on the node."""
    pr = exp.get("prep") or {}
    return bool(pr.get("queries") or pr.get("queries_src"))


def _node_path(p: str) -> str:
    """A node path as a bash word: ~/x as "$HOME/x", a relative path under the stage ($W)."""
    if p.startswith("~/"):
        return '"$HOME/' + p[2:] + '"'
    return shlex.quote(p) if os.path.isabs(p) else '"$W/' + p + '"'


LOCAL_QUERIES_TIMEOUT_S = 3600   # a queries step reads one queries file; an hour means stuck


def local_queries(exp: dict, stage: str, dry_run: bool) -> dict | None:
    """Run the experiment's queries step here, into the stage, as node_prep would run it on the
    node: the same script with the same arguments (its output dir, the directory of
    queries.path, becomes the stage's PREPARED dir; a prep.stage path becomes its staged copy),
    or the same copy of prep.queries_src. Only the file the run reads (queries.path) is kept in
    the stage; every output's sha256 is recorded. None when the experiment has no such step.
    It runs under this (the launcher's) Python, so the values match a node-side run but the
    parquet bytes may not. PrepError on any failure (the caller removes the partial launch).
    dry_run: nothing is run, the record says what would be."""
    import subprocess
    import sys
    pr = exp.get("prep") or {}
    if not has_node_queries_step(exp):
        return None
    qpath = exp["queries"]["path"]
    want = os.path.basename(qpath)
    out_dir = os.path.join(stage, PREPARED)
    rec = {"ran": "locally, at launch (bench launch: cold-node mode)", "ships": f"{PREPARED}/{want}",
           "links_to": qpath}
    if pr.get("queries"):
        q = pr["queries"]
        staged = {d["path"] for d in pr.get("stage") or []}
        node_out = os.path.dirname(qpath)
        args = [out_dir if x == node_out else os.path.join(stage, x) if x in staged
                else paths.expand(x) for x in q["args"]]
        rec.update(script=q["script"], args=list(q["args"]))
        cmd = [sys.executable, os.path.join(stage, q["script"]), *args]
    else:
        rec.update(copy_of=pr["queries_src"])
        cmd = None
    if dry_run:
        rec["dry_run"] = "WOULD run it (dry run: nothing run, nothing shipped)"
        return rec
    os.makedirs(out_dir, exist_ok=True)
    if cmd is not None:
        try:
            p = subprocess.run(cmd, capture_output=True, text=True, timeout=LOCAL_QUERIES_TIMEOUT_S)
        except subprocess.TimeoutExpired:
            raise PrepError(f"local queries step {q['script']} did not finish within "
                            f"{LOCAL_QUERIES_TIMEOUT_S} s (killed)") from None
        except OSError as exc:
            raise PrepError(f"local queries step {q['script']}: {exc}") from None
        if p.returncode != 0:
            raise PrepError(f"local queries step {q['script']} exit {p.returncode}: "
                            f"{paths.mask(p.stderr[-1500:])}")
        rec["stdout"] = paths.mask(p.stdout[-2000:])
    else:
        import pyarrow.fs as pafs
        try:
            fs, src = pafs.FileSystem.from_uri(paths.expand(pr["queries_src"]))
            with fs.open_input_stream(src) as i, open(os.path.join(out_dir, want), "wb") as o:
                shutil.copyfileobj(i, o, 1 << 24)
        except (OSError, ValueError) as exc:
            raise PrepError(f"local copy of prep.queries_src: {paths.mask(str(exc))[-500:]}") from None
    outs = {}
    for name in sorted(os.listdir(out_dir)):
        f = os.path.join(out_dir, name)
        h = hashlib.sha256()
        with open(f, "rb") as fh:
            for b in iter(lambda: fh.read(1 << 22), b""):
                h.update(b)
        outs[name] = {"sha256": h.hexdigest(), "bytes": os.path.getsize(f)}
        if name != want:   # not read by the run: recorded, not shipped
            os.remove(f)
    if want not in outs:
        raise PrepError(f"local queries step wrote no {want} (queries.path {qpath}): {sorted(outs)}")
    rec.update(outputs=outs, sha256=outs[want]["sha256"])
    return rec


def local_queries_node_lines(exp: dict) -> list[str]:
    """The node's queries step for a cold-node launch: link the shipped file into place
    (no Python, the file itself is not read)."""
    if not has_node_queries_step(exp):
        return []
    qpath = exp["queries"]["path"]
    want = os.path.basename(qpath)
    dst = _node_path(qpath)
    return ['log "STEP queries: prepared at launch (cold-node mode), linked into place"',
            f'mkdir -p "$(dirname {dst})" && ln -sfn "$W/{PREPARED}/{want}" {dst} '
            f'|| {{ log "FAIL link the shipped queries file"; exit 1; }}']


# ---------------------------------------------------------------------------------------------
# local steps
# ---------------------------------------------------------------------------------------------
def data_plan(exp: dict, srcs: dict) -> list[dict]:
    """prep.stage with each source resolved (`--data-src KEY=PATH` overrides one)."""
    out = []
    for d in (exp.get("prep") or {}).get("stage") or []:
        out.append({**d, "source": srcs.get(d["key"]) or prep_source(d["source"])})
    return out


def stage_data(stage: str, plan: list[dict]) -> list[str]:
    """Copy the data into the stage; returns the lines for STAGED."""
    lines = []
    for d in plan:
        if not os.path.isfile(d["source"]):
            raise PrepError(f"data source {d['source']} not found ({d['key']}; --data-src {d['key']}=PATH)")
        raw = open(d["source"], "rb").read()
        md5 = hashlib.md5(raw).hexdigest()[:12]
        sha = hashlib.sha256(raw).hexdigest()   # the full source hash, in STAGED
        del raw
        if d["how"] == "copy":
            p = os.path.join(stage, d["path"])
            os.makedirs(os.path.dirname(p), exist_ok=True)
            shutil.copy2(d["source"], p)
        elif d["how"] == "filtered_queries":
            import pyarrow.parquet as pq
            q = pq.read_table(d["source"])
            drop = [c for c in d["drop_columns"] if c in q.column_names]
            if drop:
                q = q.drop_columns(drop)
            os.makedirs(os.path.dirname(os.path.join(stage, d["path"])), exist_ok=True)
            pq.write_table(q, os.path.join(stage, d["path"]))
        lines.append(f"data {d['path']}: {d['how']} of {d['source']} md5 {md5} sha256 {sha}")
    return lines
