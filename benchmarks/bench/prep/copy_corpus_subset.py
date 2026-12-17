"""Copy the corpus files an experiment or sweep reads to a local directory, for the S3-vs-local
confirmation runs (`--set corpus.path=<DEST>/`).

The files are exactly the ones the legs read: the corpus listed as the harness lists it
(bench.data.sources.list_parquet: sorted by full path, recursive when `corpus.recursive` is set),
then the first `subset.files` (or --files). Each file keeps its path below the corpus prefix, so
DEST lists the same files in the same order and a leg pointed at DEST reads the same rows. A
file already at DEST with the expected size is kept, so a second run only fills in what is
missing. DEST must hold no other parquet files that would sort into the subset; that is checked
after the copy.

Run on the node from a launch's stage (the benchmarks root, so private paths and relative paths
resolve), with the paper env active:

    python -m bench.prep.copy_corpus_subset experiments/sweeps/sparse_fineweb_confirm.yaml \\
        /opt/dlocal/fineweb/
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import os
import sys
import time

CHUNK = 64 << 20   # bytes per read: bounded memory per copy thread


def subset_refs(file: str, files: int | None):
    """(experiment, fs, corpus prefix path, [FileRef]) for the files the legs read."""
    import pyarrow.fs as pafs

    from bench import experiment as E
    from bench import leg
    from bench.data.sources import list_parquet
    if "sweep" in E.load_raw(file):
        e, _, _ = E.load_sweep(file)
    else:
        e = E.load(file)
    n = files or (e.get("subset") or {}).get("files")
    if not n:
        raise SystemExit(f"{file}: no subset.files; give --files N")
    url = leg.corpus_url(e["corpus"])
    fs, refs = list_parquet(url, recursive=bool(e["corpus"].get("recursive")))
    if len(refs) < n:
        raise SystemExit(f"{url}: {len(refs)} parquet files, fewer than the {n} asked for")
    _, prefix = pafs.FileSystem.from_uri(url if "://" in url else os.path.abspath(url))
    return e, fs, prefix.rstrip("/"), refs[:n]


def rel_path(path: str, prefix: str) -> str:
    """A listed file's path below the corpus prefix (the prefix itself when it names one file)."""
    if path == prefix:
        return os.path.basename(path)
    if not path.startswith(prefix + "/"):
        raise SystemExit(f"{path}: not under the corpus prefix {prefix}")
    return path[len(prefix) + 1:]


def copy_one(fs, ref, dest_path: str) -> int:
    """Copy one file (via a .part file, renamed when complete); returns the bytes written."""
    if os.path.isfile(dest_path) and os.path.getsize(dest_path) == ref.size:
        return 0
    os.makedirs(os.path.dirname(dest_path), exist_ok=True)
    tmp = dest_path + ".part"
    n = 0
    with fs.open_input_stream(ref.path) as src, open(tmp, "wb") as out:
        while True:
            buf = src.read(CHUNK)
            if not buf:
                break
            out.write(buf)
            n += len(buf)
    if n != ref.size:
        os.remove(tmp)
        raise RuntimeError(f"{ref.path}: copied {n} bytes, listed {ref.size}")
    os.replace(tmp, dest_path)
    return n


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m bench.prep.copy_corpus_subset",
                                 description=__doc__.split("\n\n")[0])
    ap.add_argument("file", help="experiment or sweep file (its corpus and subset.files)")
    ap.add_argument("dest", help="local directory to copy into (pass it as corpus.path)")
    ap.add_argument("--files", type=int, default=None,
                    help="copy the first N files instead of the file's subset.files")
    ap.add_argument("--threads", type=int, default=8, help="files copied at once")
    a = ap.parse_args(argv)
    if a.files is not None and a.files < 1:
        ap.error("--files must be >= 1")
    if a.threads < 1:
        ap.error("--threads must be >= 1")
    from bench.data.sources import list_parquet
    _, fs, prefix, refs = subset_refs(a.file, a.files)
    dest = os.path.abspath(os.path.expanduser(a.dest))
    rels = [rel_path(r.path, prefix) for r in refs]
    total = sum(r.size for r in refs)
    print(f"copying {len(refs)} files, {total / 1e9:.2f} GB, to {dest}", flush=True)
    t0 = time.time()
    with cf.ThreadPoolExecutor(a.threads) as ex:
        done = list(ex.map(lambda rr: copy_one(fs, rr[0], os.path.join(dest, rr[1])),
                           zip(refs, rels)))
    print(f"copied {sum(done) / 1e9:.2f} GB in {time.time() - t0:.0f} s "
          f"({sum(1 for d in done if d == 0)} files already there)", flush=True)
    # the legs list DEST the same way: its first files must be exactly the copied ones
    _, local = list_parquet(dest + "/", recursive=True)
    got = [rel_path(r.path, dest) for r in local[:len(rels)]]
    if got != rels:
        print(f"FAIL: {dest} lists other parquet files among the subset (first mismatch: "
              f"{next((g for g, w in zip(got, rels) if g != w), 'a missing file')!r}); "
              "remove them", file=sys.stderr)
        return 1
    if len(local) > len(rels):
        print(f"note: {dest} holds {len(local) - len(rels)} more parquet files after the subset "
              "(not read by a run with this subset)")
    print(f"ok: --set corpus.path={dest}/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
