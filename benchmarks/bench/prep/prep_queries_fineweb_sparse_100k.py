#!/usr/bin/env python3
"""Write a 100,000-query FineWeb sparse queries file: the 10,000 sparse queries, repeated.

    python prep_queries_fineweb_sparse_100k.py SRC OUT [--copies 10]

SRC is the MS MARCO shared queries file (ms_marco_shared_queries_fp32.parquet). Its sparse
benchmark queries are the `query_set == "dense_sparse"` rows (10,000). OUT is the file to write.

Each of the `--copies` copies keeps every column and row of those 10,000 rows in file order;
copy r's query_id is the original id + r * 1,000,000,000, so ids stay unique and the original
id is `query_id % 1_000_000_000`. Every copy keeps query_set "dense_sparse", so the pruning
ablation's sparse configs select all of the copies unchanged.

The repeats are duplicates, not new queries: this scales the query count (the GPU work per
corpus file) for a block-skip ablation, it is not a 100k-distinct-query benchmark. Every copy
of a query gets the same top-k, which the output can be checked against.

Run the pruning ablation's sparse pair on it with

    python experiments/ablation/pruning/run_ablation.py --modalities sparse \\
        --queries OUT --any-query-counts

(`--any-query-counts` because the driver otherwise expects the shared file's per-set counts).
"""
import argparse

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.fs as pafs
import pyarrow.parquet as pq

SET = "dense_sparse"
ROWS = 10000
ID_STRIDE = 1_000_000_000
# the columns the pruning ablation driver checks the queries file for
REQUIRED = ("query_id", "query_set", "dense_embedding", "sparse_embedding")


def main(src: str, out: str, copies: int) -> None:
    if copies < 1:
        raise SystemExit("--copies must be at least 1")
    fs, path = (pafs.FileSystem.from_uri(src) if "://" in src
                else (pafs.LocalFileSystem(), src))
    t = pq.read_table(path, filesystem=fs)
    print(f"{src}: {t.num_rows} rows")
    missing = [c for c in REQUIRED if c not in t.schema.names]
    if missing:
        raise SystemExit(f"{src}: missing column(s) {missing} (the sparse runs need the full file)")
    t = t.filter(pc.equal(t["query_set"], SET))
    if t.num_rows != ROWS:
        raise SystemExit(f"query_set {SET!r}: {t.num_rows} rows, expected {ROWS}")
    qid = t["query_id"].to_numpy()
    if len(np.unique(qid)) != len(qid):
        raise SystemExit(f"query_id is not unique within query_set {SET!r}")
    if qid.min() < 0 or qid.max() >= ID_STRIDE:
        raise SystemExit(f"query_id outside [0, {ID_STRIDE}): copies' ids would collide")
    nnz = pc.list_value_length(pc.struct_field(t["sparse_embedding"], "indices"))
    if pc.min(nnz).as_py() == 0:
        raise SystemExit("a query has an empty sparse embedding")

    i = t.schema.get_field_index("query_id")
    id_type = t.schema.field(i).type
    parts = [t.set_column(i, "query_id",
                          pc.add(t["query_id"], pa.scalar(r * ID_STRIDE, id_type)))
             for r in range(copies)]
    outt = pa.concat_tables(parts)
    ids = outt["query_id"].to_numpy()
    if len(np.unique(ids)) != len(ids):
        raise SystemExit("output query_id is not unique")
    pq.write_table(outt, out, row_group_size=2048)
    print(f"wrote {out} ({outt.num_rows} rows = {ROWS} x {copies}, "
          f"query_id = original + copy * {ID_STRIDE})")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src")
    ap.add_argument("out")
    ap.add_argument("--copies", type=int, default=10)
    a = ap.parse_args()
    main(a.src, a.out, a.copies)
