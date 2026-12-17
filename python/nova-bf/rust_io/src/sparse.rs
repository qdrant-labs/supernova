//! Native Parquet decoder for sparse vectors into caller-provided CSR buffers.
//!
//! `decode_sparse` decodes previously fetched data, while `read_sparse`
//! overlaps column-chunk downloads with decoding.
//!
//! - Reuses the dense decoder's page parser, encoding readers, and codecs.
//!   Decodes directly into CSR buffers without intermediate Arrow arrays.
//! - Uses footer metadata to assign disjoint output ranges, allowing row
//!   groups to decode in parallel. When exact nonzero counts are unavailable,
//!   reserves upper-bound ranges and compacts them after decoding.
//! - Preserves stored index and value bits to match PyArrow output. Null
//!   structs and lists become empty rows and are counted separately.
//! - Rejects mismatched list lengths, null elements, and unsupported layouts,
//!   allowing the caller to fall back to PyArrow.

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use parquet::basic::{ConvertedType, LogicalType, Repetition, Type as PhysicalType};
use parquet::file::metadata::{ColumnChunkMetaData, ParquetMetaDataReader};
use parquet::schema::types::Type as SchemaType;

use crate::dense::{
    self, level_width, page_cap, parse_page_header, unpack, Codec, DResult, DenseError, Hybrid, Run, run_units,
    ENC_PLAIN, ENC_PLAIN_DICTIONARY, ENC_RLE, ENC_RLE_DICTIONARY, PAGE_DATA, PAGE_DATA_V2, PAGE_DICT,
    PAGE_INDEX,
};
use crate::core::{Dest, FetchError, Fetcher};

fn unsupported<T>(msg: impl Into<String>) -> DResult<T> {
    Err(DenseError::Unsupported(msg.into()))
}

fn corrupt<T>(msg: impl Into<String>) -> DResult<T> {
    Err(DenseError::Corrupt(msg.into()))
}

fn invalid<T>(msg: impl Into<String>) -> DResult<T> {
    Err(DenseError::Invalid(msg.into()))
}

/// Definition-level thresholds of one leaf (`struct.list.repeated.element`).
/// An entry with level `d` is: a null struct row if `d < d_struct`, a null
/// list if `d < d_list`, an empty list if `d < d_rep`, a null element if
/// `d < max_def`, else a value.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Levels {
    pub d_struct: i16,
    pub d_list: i16,
    pub d_rep: i16,
    pub max_def: i16,
}

/// One leaf's column chunk in one row group.
#[derive(Debug, Clone)]
pub struct LeafChunk {
    /// File byte range of the chunk (dictionary page included).
    pub offset: u64,
    pub len: u64,
    /// Levels in the chunk (values + empty/null rows).
    pub num_values: u64,
    pub codec: Codec,
}

#[derive(Debug, Clone)]
pub struct RowGroupPlan {
    pub row_start: u64,
    pub n_rows: u64,
    /// Where this row group's nonzeros go in the output, and how many it may
    /// write (exact with histograms, else its level count).
    pub base: u64,
    pub cap: u64,
    pub indices: LeafChunk,
    pub values: LeafChunk,
}

/// Everything needed to decode one file's sparse column, from the footer.
#[derive(Debug, Clone)]
pub struct SparsePlan {
    /// The object the footer was read from (empty for a plan made from
    /// footer bytes alone), and its ETag: every chunk read of the plan must
    /// match it, so a file rewritten mid-read is never stitched together.
    pub url: String,
    pub etag: Option<String>,
    pub column: String,
    pub n_rows: u64,
    /// Bytes per value: 4 (float32) or 2 (float16).
    pub value_elem: usize,
    /// The indices' stored integer type: "int32", "uint32", "int16", ...
    pub index_dtype: &'static str,
    pub idx_levels: Levels,
    pub val_levels: Levels,
    pub row_groups: Vec<RowGroupPlan>,
    /// Upper bound on the nonzeros (all index levels).
    pub nnz_bound: u64,
    /// Exact nonzeros, from the footer's level histograms (None if absent).
    pub nnz_exact: Option<u64>,
}

impl SparsePlan {
    /// Entries the indices / values buffers must hold.
    pub fn capacity(&self) -> u64 {
        self.nnz_exact.unwrap_or(self.nnz_bound)
    }

    pub fn value_dtype(&self) -> &'static str {
        if self.value_elem == 2 { "float16" } else { "float32" }
    }

    pub fn column_bytes(&self) -> u64 {
        self.row_groups.iter().map(|r| r.indices.len + r.values.len).sum()
    }

    pub fn codec(&self) -> &'static str {
        self.row_groups.first().map_or("uncompressed", |r| r.indices.codec.name())
    }

    /// Bytes of the largest column chunk: the biggest staging buffer a
    /// pipelined read of this plan takes (0 with no row groups).
    pub fn max_chunk_bytes(&self) -> u64 {
        self.row_groups.iter().flat_map(|r| [r.indices.len, r.values.len]).max().unwrap_or(0)
    }

    /// Column chunks a pipelined read fetches (two per row group).
    pub fn num_chunks(&self) -> usize {
        2 * self.row_groups.len()
    }
}

// ---------------------------------------------------------------------------
// Footer -> plan
// ---------------------------------------------------------------------------

pub(crate) fn rep_of(t: &SchemaType) -> Repetition {
    let i = t.get_basic_info();
    if i.has_repetition() { i.repetition() } else { Repetition::REQUIRED }
}

pub(crate) fn annotated(t: &SchemaType) -> bool {
    let i = t.get_basic_info();
    i.logical_type_ref().is_some() || i.converted_type() != ConvertedType::NONE
}

/// Levels of `struct.<name>` if it is a standard three-level list of one
/// primitive (`optional group name (LIST) { repeated group list { element } }`).
pub(crate) fn list_levels(parent_def: i16, field: &SchemaType, column: &str) -> DResult<Levels> {
    let name = field.name();
    let bad = || unsupported::<Levels>(format!("{column}.{name} is not a standard 3-level list of one primitive"));
    if !field.is_group() || rep_of(field) == Repetition::REPEATED || field.get_fields().len() != 1 {
        return bad();
    }
    let info = field.get_basic_info();
    let is_list = matches!(info.logical_type_ref(), Some(LogicalType::List))
        || (info.logical_type_ref().is_none() && info.converted_type() == ConvertedType::LIST);
    if !is_list {
        return bad();
    }
    let r = &field.get_fields()[0];
    if !r.is_group() || rep_of(r) != Repetition::REPEATED || annotated(r) || r.get_fields().len() != 1
        || r.name() == "array" || r.name() == format!("{name}_tuple")
    {
        return bad();
    }
    let e = &r.get_fields()[0];
    if !e.is_primitive() || rep_of(e) == Repetition::REPEATED {
        return bad();
    }
    let d_list = parent_def + (rep_of(field) == Repetition::OPTIONAL) as i16;
    let d_rep = d_list + 1;
    let max_def = d_rep + (rep_of(e) == Repetition::OPTIONAL) as i16;
    Ok(Levels { d_struct: parent_def, d_list, d_rep, max_def })
}

/// Checks every row group's chunks get, empty ones included (as for dense:
/// pyarrow builds the codec and the chunk range for each): the chunk's codec
/// and where it starts in the file.
pub(crate) fn check_chunk(cc: &ColumnChunkMetaData, file_size: u64) -> DResult<(Codec, i64)> {
    if cc.num_values() < 0 || cc.compressed_size() < 0 {
        return corrupt("negative count in footer");
    }
    let codec = Codec::from_parquet(cc.compression())?;
    let start = match cc.dictionary_page_offset() {
        Some(d) if d > 0 && d < cc.data_page_offset() => d,
        _ => cc.data_page_offset(),
    };
    if start < 0
        || cc.dictionary_page_offset().is_some_and(|d| d < 0)
        || (start as u64).saturating_add(cc.compressed_size() as u64) > file_size
    {
        return corrupt("column chunk range outside the file");
    }
    Ok((codec, start))
}

/// `check_chunk`, then the chunk's byte range and level count for decoding.
pub(crate) fn leaf_chunk(cc: &ColumnChunkMetaData, file_size: u64) -> DResult<LeafChunk> {
    let (codec, start) = check_chunk(cc, file_size)?;
    if start < 4 {
        return corrupt("bad column chunk range in footer");
    }
    let (offset, len) = (start as u64, cc.compressed_size() as u64);
    if offset.checked_add(len).map_or(true, |e| e > file_size) {
        return corrupt(format!("column chunk [{offset}, +{len}) runs past the file ({file_size} bytes)"));
    }
    Ok(LeafChunk { offset, len, num_values: cc.num_values() as u64, codec })
}

/// Plan decoding of top-level sparse column `column` from the raw thrift
/// footer (without its length and magic). `use_histograms`: take exact
/// nonzero counts from the footer's level histograms when present (else
/// row groups are placed by upper bound and closed up after decoding).
pub fn plan_sparse(footer: &[u8], column: &str, file_size: u64, use_histograms: bool) -> DResult<SparsePlan> {
    let md = ParquetMetaDataReader::decode_metadata(footer).map_err(|e| DenseError::Corrupt(format!("footer: {e}")))?;
    let schema = md.file_metadata().schema_descr();
    let root = schema.root_schema();
    {
        let mut seen = std::collections::HashSet::new();
        if let Some(t) = root.get_fields().iter().find(|t| !seen.insert(t.name())) {
            return unsupported(format!("duplicate top-level field {:?}", t.name()));
        }
    }
    let top = root
        .get_fields()
        .iter()
        .find(|t| t.name() == column)
        .ok_or_else(|| DenseError::Unsupported(format!("no top-level column {column:?}")))?;
    if !top.is_group() || annotated(top) || rep_of(top) == Repetition::REPEATED {
        return unsupported(format!("column {column:?} is not a struct"));
    }
    let d_struct = (rep_of(top) == Repetition::OPTIONAL) as i16;
    let child = |n: &str| {
        let mut it = top.get_fields().iter().filter(|f| f.name() == n);
        match (it.next(), it.next()) {
            (Some(f), None) => Ok(f.clone()),
            _ => unsupported(format!("struct {column:?} needs exactly one field {n:?}")),
        }
    };
    let (fi, fv) = (child("indices")?, child("values")?);
    let (idx_levels, val_levels) = (list_levels(d_struct, &fi, column)?, list_levels(d_struct, &fv, column)?);

    let leaf_of = |n: &str| -> DResult<usize> {
        let v: Vec<usize> = (0..schema.num_columns())
            .filter(|&i| {
                let c = schema.column(i);
                let p = c.path().parts();
                p.len() >= 2 && p[0] == column && p[1] == n
            })
            .collect();
        if v.len() != 1 {
            return unsupported(format!("{column}.{n} has {} leaves", v.len()));
        }
        Ok(v[0])
    };
    let (li, lv) = (leaf_of("indices")?, leaf_of("values")?);
    for (l, lev) in [(li, idx_levels), (lv, val_levels)] {
        let cd = schema.column(l);
        if cd.max_rep_level() != 1 || cd.max_def_level() != lev.max_def {
            return unsupported(format!("leaf {} has levels rep {} def {}", cd.path(), cd.max_rep_level(), cd.max_def_level()));
        }
    }
    let ic = schema.column(li);
    // The index type must come from a logical type annotation (or none at
    // all). Files that give it only by a legacy converted type (INT_32,
    // UINT_32, UINT_16, ...: DuckDB writes these) are refused, so callers
    // fall back to pyarrow.
    let index_dtype = match (ic.physical_type(), ic.logical_type_ref(), ic.converted_type()) {
        (PhysicalType::INT32, None, ConvertedType::NONE) => "int32",
        (PhysicalType::INT32, Some(LogicalType::Integer(it)), _) => {
            let (bit_width, is_signed) = (it.bit_width, it.is_signed);
            match (bit_width, is_signed) {
                (32, true) => "int32",
                (32, false) => "uint32",
                (16, true) => "int16",
                (16, false) => "uint16",
                (8, true) => "int8",
                (8, false) => "uint8",
                _ => return unsupported(format!("index integer width {bit_width}")),
            }
        }
        (t, l, _) => return unsupported(format!("index type {t:?} (logical {l:?}); only 32-bit-stored integers")),
    };
    let vc = schema.column(lv);
    let value_elem = match vc.physical_type() {
        PhysicalType::FLOAT if vc.logical_type_ref().is_none() => 4usize,
        PhysicalType::FIXED_LEN_BYTE_ARRAY
            if vc.type_length() == 2 && matches!(vc.logical_type_ref(), Some(LogicalType::Float16)) =>
        {
            2usize
        }
        t => return unsupported(format!("value type {t:?} (logical {:?}); only float32 / float16", vc.logical_type_ref())),
    };

    // The same footer checks the column fetch path applies (pyarrow refuses
    // these footers, or reads them differently).
    dense::chunk_spans(footer, &[li, lv])?;

    let check_chunk = |cc: &ColumnChunkMetaData| check_chunk(cc, file_size);
    let leaf = |cc: &ColumnChunkMetaData| leaf_chunk(cc, file_size);
    let ovf = || DenseError::Corrupt("counts in the footer overflow".into());
    let mut row_groups = Vec::with_capacity(md.num_row_groups());
    let (mut row_start, mut bound, mut exact) = (0u64, 0u64, Some(0u64));
    let mut caps = Vec::new();
    for rg in md.row_groups() {
        if rg.num_rows() < 0 {
            return corrupt("negative count in footer");
        }
        let n_rows = rg.num_rows() as u64;
        check_chunk(rg.column(li))?;
        check_chunk(rg.column(lv))?;
        if n_rows == 0 {
            if rg.column(li).num_values() != 0 || rg.column(lv).num_values() != 0 {
                return corrupt("row group with 0 rows holds values");
            }
            continue;
        }
        let (ci, cv) = (rg.column(li), rg.column(lv));
        let (indices, values) = (leaf(ci)?, leaf(cv)?);
        bound = bound.checked_add(indices.num_values).ok_or_else(ovf)?;
        // nonzeros = index levels at d_rep or above (null elements are
        // refused during decode, so counting them here is harmless).
        let hist_nnz = ci.definition_level_histogram().filter(|_| use_histograms).and_then(|h| {
            let v = h.values();
            (v.len() == idx_levels.max_def as usize + 1 && v.iter().all(|&c| c >= 0))
                .then(|| v[idx_levels.d_rep as usize..].iter().map(|&c| c as u64).sum::<u64>())
        });
        exact = match (exact, hist_nnz) {
            (Some(e), Some(h)) if h <= indices.num_values => e.checked_add(h),
            _ => None,
        };
        caps.push((indices.num_values, hist_nnz));
        row_groups.push(RowGroupPlan { row_start, n_rows, base: 0, cap: 0, indices, values });
        row_start = row_start.checked_add(n_rows).ok_or_else(ovf)?;
    }
    // Offsets into the outputs: exact when every row group has a histogram.
    let mut base = 0u64;
    for (r, (levels, hist)) in row_groups.iter_mut().zip(caps) {
        r.base = base;
        r.cap = if exact.is_some() { hist.unwrap() } else { levels };
        base += r.cap;
    }
    if bound > isize::MAX as u64 / 8 {
        return corrupt("nonzero count in footer too large");
    }
    Ok(SparsePlan {
        url: String::new(),
        etag: None,
        column: column.to_string(),
        n_rows: row_start,
        value_elem,
        index_dtype,
        idx_levels,
        val_levels,
        row_groups,
        nnz_bound: bound,
        nnz_exact: exact,
    })
}

// ---------------------------------------------------------------------------
// Level / value decoding
// ---------------------------------------------------------------------------

/// Values `k0 .. k0 + out.len()` of a bit-packed run, `bw` bits each.
#[inline]
fn unpack_into(bytes: &[u8], bw: u32, k0: usize, out: &mut [u32]) {
    if bw == 0 {
        out.fill(0);
        return;
    }
    let mask = if bw == 32 { u32::MAX as u64 } else { (1u64 << bw) - 1 };
    let bw = bw as usize;
    for (j, o) in out.iter_mut().enumerate() {
        let bit = (k0 + j) * bw;
        let byte = bit >> 3;
        *o = if byte + 8 <= bytes.len() {
            let w = u64::from_le_bytes(bytes[byte..byte + 8].try_into().unwrap());
            ((w >> (bit & 7)) & mask) as u32
        } else {
            unpack(bytes, bw as u32, k0 + j)
        };
    }
}

/// The first `n` levels of an RLE / bit-packed stream, one byte each.
pub(crate) fn expand_levels(data: &[u8], bw: u32, n: usize, out: &mut Vec<u8>) -> DResult<()> {
    out.clear();
    out.reserve(n);
    let mut h = Hybrid::with_strict(data, bw, true)?;
    let mut tmp = [0u32; 256];
    while out.len() < n {
        match h.next_run()? {
            None => return corrupt(format!("levels end after {} of {n}", out.len())),
            Some(Run::Rle { value, count }) => {
                let c = count.min(n - out.len());
                out.resize(out.len() + c, value as u8);
            }
            Some(Run::Packed { bytes, count }) => {
                let c = count.min(n - out.len());
                let mut k = 0;
                while k < c {
                    let m = (c - k).min(tmp.len());
                    unpack_into(bytes, bw, k, &mut tmp[..m]);
                    out.extend(tmp[..m].iter().map(|&v| v as u8));
                    k += m;
                }
            }
        }
    }
    Ok(())
}

/// Copy `n` dictionary-encoded values (indices in `data`) into `out`.
fn gather_dict<const E: usize>(data: &[u8], dict: &[[u8; E]], out: &mut [[u8; E]]) -> DResult<()> {
    let n = out.len();
    let Some((&bw, rest)) = data.split_first() else {
        return corrupt("dictionary-encoded page holds no bit width");
    };
    if bw > 32 {
        return corrupt(format!("dictionary index bit width {bw}"));
    }
    let bad = |i: u32| DenseError::Corrupt(format!("dictionary index {i} >= dictionary size {}", dict.len()));
    let mut h = Hybrid::new(rest, bw as u32)?;
    let mut idx = [0u32; 512];
    let mut w = 0usize;
    while w < n {
        match h.next_run()? {
            None => return corrupt(format!("dictionary indices end after {w} of {n}")),
            Some(Run::Rle { value, count }) => {
                let c = count.min(n - w);
                let v = *dict.get(value as usize).ok_or_else(|| bad(value))?;
                out[w..w + c].fill(v);
                w += c;
            }
            Some(Run::Packed { bytes, count }) => {
                let c = count.min(n - w);
                let mut k = 0;
                while k < c {
                    let m = (c - k).min(idx.len());
                    unpack_into(bytes, bw as u32, k, &mut idx[..m]);
                    let mx = idx[..m].iter().copied().max().unwrap_or(0);
                    if mx as usize >= dict.len() {
                        return Err(bad(mx));
                    }
                    for (o, &i) in out[w..w + m].iter_mut().zip(&idx[..m]) {
                        *o = dict[i as usize];
                    }
                    k += m;
                    w += m;
                }
            }
        }
    }
    Ok(())
}

/// What one leaf's chunk decoded to.
#[derive(Debug, Default)]
struct LeafResult {
    /// Row starts relative to the row group, plus the end: n_rows + 1 entries.
    offsets: Vec<u64>,
    /// Values written.
    written: u64,
    /// Largest stored index bit pattern (indices leaf only).
    max: u32,
    /// Smallest / largest stored index as a signed 32-bit number (indices
    /// leaf only; `i32::MAX` / `i32::MIN` with nothing written).
    smin: i32,
    smax: i32,
    null_rows: u64,
    null_lists: u64,
}

/// Per-chunk running state of the level walk.
struct Walk<'a> {
    lv: Levels,
    n_rows: u64,
    offsets: &'a mut Vec<u64>,
    /// Values so far in this chunk.
    w: u64,
    null_rows: u64,
    null_lists: u64,
}

impl Walk<'_> {
    #[inline]
    fn row_start(&mut self) -> DResult<()> {
        if self.offsets.len() as u64 >= self.n_rows {
            return corrupt(format!("column chunk holds more than its {} rows", self.n_rows));
        }
        self.offsets.push(self.w);
        Ok(())
    }

    /// Levels of one page where every definition level is `max_def`: each
    /// entry is a value, so only the repetition levels matter.
    fn all_present(&mut self, rep: &[u8], n: usize) -> DResult<()> {
        let mut h = Hybrid::with_strict(rep, 1, true)?;
        let mut seen = 0usize;
        while seen < n {
            match h.next_run()? {
                None => return corrupt(format!("repetition levels end after {seen} of {n}")),
                Some(Run::Rle { value, count }) => {
                    let c = count.min(n - seen);
                    match value {
                        0 => {
                            for _ in 0..c {
                                self.row_start()?;
                                self.w += 1;
                            }
                        }
                        _ => {
                            // value is 1 (bit width 1)
                            if self.offsets.is_empty() {
                                return corrupt("column chunk starts mid-row");
                            }
                            self.w += c as u64;
                        }
                    }
                    seen += c;
                }
                Some(Run::Packed { bytes, count }) => {
                    let c = count.min(n - seen);
                    for k in 0..c {
                        if (bytes[k >> 3] >> (k & 7)) & 1 == 0 {
                            self.row_start()?;
                        } else if self.offsets.is_empty() {
                            return corrupt("column chunk starts mid-row");
                        }
                        self.w += 1;
                    }
                    seen += c;
                }
            }
        }
        Ok(())
    }

    /// Levels of a page with empty / null rows (or null elements).
    fn general(&mut self, reps: &[u8], defs: &[u8]) -> DResult<()> {
        let lv = self.lv;
        for (&r, &d) in reps.iter().zip(defs) {
            let d = d as i16;
            if d > lv.max_def {
                return corrupt(format!("definition level {d} above the maximum {}", lv.max_def));
            }
            match r {
                0 => self.row_start()?,
                1 => {
                    if self.offsets.is_empty() {
                        return corrupt("column chunk starts mid-row");
                    }
                    if d < lv.d_rep {
                        return corrupt("an empty or null list continues a row");
                    }
                }
                _ => return corrupt(format!("repetition level {r}")),
            }
            if d == lv.max_def {
                self.w += 1;
            } else if d >= lv.d_rep {
                return unsupported("null element in a sparse list");
            } else if d < lv.d_struct {
                self.null_rows += 1;
            } else if d < lv.d_list {
                self.null_lists += 1;
            }
        }
        Ok(())
    }
}

/// Decode one leaf's column chunk (`buf`) into `out` (`E` bytes a value);
/// for the indices leaf, also track the largest index.
fn decode_leaf<const E: usize>(
    chunk: &LeafChunk,
    buf: &[u8],
    lv: Levels,
    n_rows: u64,
    out: &mut [[u8; E]],
    indices_leaf: bool,
) -> DResult<LeafResult> {
    let total = chunk.num_values;
    let mut offsets = Vec::with_capacity(n_rows as usize + 1);
    let mut walk = Walk { lv, n_rows, offsets: &mut offsets, w: 0, null_rows: 0, null_lists: 0 };
    let def_bw = level_width(lv.max_def);
    let mut dict: Option<Vec<[u8; E]>> = None;
    let mut scratch = Vec::new();
    let (mut reps, mut defs) = (Vec::new(), Vec::new());
    let mut pos = 0usize;
    let mut done = 0u64; // levels so far
    let mut prev_nonempty_data = false;
    let mut max = 0u32;
    let (mut smin, mut smax) = (i32::MAX, i32::MIN);

    while done < total {
        if pos >= buf.len() {
            return corrupt(format!("column chunk ends after {done} of {total} levels"));
        }
        let h = parse_page_header(&buf[pos..])?;
        let body_start = pos + h.header_len;
        let body_end = body_start
            .checked_add(h.compressed as usize)
            .filter(|&e| e <= buf.len())
            .ok_or_else(|| DenseError::Corrupt("page runs past its column chunk".into()))?;
        let body = &buf[body_start..body_end];
        pos = body_end;
        let usize_u = h.uncompressed as usize;
        match h.page_type {
            PAGE_DICT => {
                prev_nonempty_data = false;
                if dict.is_some() {
                    return corrupt("two dictionary pages in one column chunk");
                }
                if h.encoding != ENC_PLAIN && h.encoding != ENC_PLAIN_DICTIONARY {
                    return unsupported(format!("dictionary page encoding {}", h.encoding));
                }
                if usize_u as u64 > total.saturating_mul(E as u64).max(64) {
                    return unsupported("dictionary page larger than its column chunk's values");
                }
                let mut d = Vec::new();
                chunk.codec.decompress_vec(body, usize_u, &mut d)?;
                if d.len() != h.num_values as usize * E {
                    return corrupt("dictionary page size does not match its value count");
                }
                let (entries, _) = d.as_chunks::<E>();
                dict = Some(entries.to_vec());
            }
            PAGE_INDEX => prev_nonempty_data = false,
            PAGE_DATA | PAGE_DATA_V2 => {
                let n = h.num_values as usize;
                if n == 0 && !prev_nonempty_data {
                    return unsupported("empty data page where pyarrow may drop or reject data");
                }
                prev_nonempty_data = n > 0;
                if done + n as u64 > total {
                    return corrupt("pages hold more levels than the column chunk");
                }
                let (rep, def, values): (&[u8], &[u8], &[u8]);
                if h.page_type == PAGE_DATA {
                    if h.rep_encoding != ENC_RLE || h.def_encoding != ENC_RLE {
                        return unsupported("BIT_PACKED (deprecated) level encoding");
                    }
                    let page: &[u8] = if chunk.codec == Codec::Uncompressed {
                        if body.len() != usize_u {
                            return corrupt("uncompressed page size mismatch");
                        }
                        body
                    } else {
                        if usize_u > page_cap(n, E) {
                            return unsupported(format!("page claims {usize_u} bytes for {n} levels"));
                        }
                        chunk.codec.decompress_vec(body, usize_u, &mut scratch)?;
                        &scratch[..]
                    };
                    let take = |p: &mut usize| -> DResult<(usize, usize)> {
                        if *p + 4 > page.len() {
                            return corrupt("level length prefix truncated");
                        }
                        let l = u32::from_le_bytes(page[*p..*p + 4].try_into().unwrap()) as usize;
                        let s = *p + 4;
                        if s + l > page.len() {
                            return corrupt("levels run past the page");
                        }
                        *p = s + l;
                        Ok((s, s + l))
                    };
                    let mut p = 0usize;
                    let (rs, re) = take(&mut p)?;
                    let (ds, de) = take(&mut p)?; // max_def >= 1 always for a list
                    rep = &page[rs..re];
                    def = &page[ds..de];
                    values = &page[p..];
                } else {
                    let (rl, dl) = (h.rep_len as usize, h.def_len as usize);
                    if rl + dl > body.len() || rl + dl > usize_u {
                        return corrupt("v2 levels run past the page");
                    }
                    rep = &body[..rl];
                    def = &body[rl..rl + dl];
                    let vbody = &body[rl + dl..];
                    let vlen = usize_u - rl - dl;
                    values = if !h.is_compressed || chunk.codec == Codec::Uncompressed {
                        if vbody.len() != vlen {
                            return corrupt("v2 values size mismatch");
                        }
                        vbody
                    } else {
                        if vlen > page_cap(n, E) {
                            return unsupported(format!("page claims {vlen} value bytes for {n} levels"));
                        }
                        chunk.codec.decompress_vec(vbody, vlen, &mut scratch)?;
                        &scratch[..]
                    };
                }

                // Levels -> row offsets; how many values this page holds.
                let w0 = walk.w;
                let mut dh = Hybrid::with_strict(def, def_bw, true)?;
                let all = n == 0
                    || matches!(dh.next_run()?, Some(Run::Rle { value, count })
                                if value as i16 == lv.max_def && count >= n);
                if all {
                    walk.all_present(rep, n)?;
                } else {
                    expand_levels(rep, 1, n, &mut reps)?;
                    expand_levels(def, def_bw, n, &mut defs)?;
                    walk.general(&reps, &defs)?;
                }
                let nv = (walk.w - w0) as usize;
                if h.page_type == PAGE_DATA_V2 && h.num_nulls as u64 != (n - nv) as u64 {
                    return unsupported("v2 page num_nulls disagrees with its levels");
                }
                let lo = w0 as usize;
                // The indices leaf fills its planned range; more values than
                // that in the values leaf means a row's lists differ in length.
                let dst = out.get_mut(lo..lo + nv).ok_or_else(|| {
                    if indices_leaf {
                        DenseError::Unsupported("chunk holds more values than the footer allows".into())
                    } else {
                        DenseError::Invalid("indices and values lists differ in length".into())
                    }
                })?;
                match h.encoding {
                    ENC_PLAIN => {
                        if values.len() != nv * E {
                            return corrupt(format!("PLAIN page holds {} value bytes for {nv} values", values.len()));
                        }
                        dst.as_flattened_mut().copy_from_slice(values);
                    }
                    ENC_PLAIN_DICTIONARY | ENC_RLE_DICTIONARY => {
                        let d = dict.as_deref().ok_or_else(|| {
                            DenseError::Corrupt("dictionary-encoded page without a dictionary page".into())
                        })?;
                        if nv > 0 {
                            gather_dict(values, d, dst)?;
                        }
                    }
                    e => return unsupported(format!("value encoding {e}")),
                }
                if indices_leaf && E == 4 {
                    for v in dst.iter() {
                        let mut b = [0u8; 4];
                        b.copy_from_slice(&v[..4]);
                        let x = u32::from_le_bytes(b);
                        max = max.max(x);
                        smin = smin.min(x as i32);
                        smax = smax.max(x as i32);
                    }
                }
                done += n as u64;
            }
            t => return unsupported(format!("page type {t}")),
        }
    }
    while pos < buf.len() {
        let h = parse_page_header(&buf[pos..])?;
        let end = (pos + h.header_len)
            .checked_add(h.compressed as usize)
            .filter(|&e| e <= buf.len())
            .ok_or_else(|| DenseError::Corrupt("page runs past its column chunk".into()))?;
        let empty_data = matches!(h.page_type, PAGE_DATA | PAGE_DATA_V2) && h.num_values == 0;
        if h.page_type != PAGE_INDEX && !empty_data {
            return unsupported(format!("{} trailing bytes after the column chunk's last level", buf.len() - pos));
        }
        pos = end;
    }
    if walk.offsets.len() as u64 != n_rows {
        return corrupt(format!("column chunk holds {} rows, footer says {n_rows}", walk.offsets.len()));
    }
    let (written, null_rows, null_lists) = (walk.w, walk.null_rows, walk.null_lists);
    offsets.push(written);
    Ok(LeafResult { offsets, written, max, smin, smax, null_rows, null_lists })
}

// ---------------------------------------------------------------------------
// Decode units and the shared finishing step
// ---------------------------------------------------------------------------
//
// A decode unit is one leaf's column chunk in one row group: unit `2g` is row
// group g's indices chunk, unit `2g + 1` its values chunk. Every unit writes
// only its own slot of the indices / values output (`unit_slot`), so units
// decode independently and in any order; `finish` then checks that each
// row's two lists agree, closes the gaps an upper-bound slot leaves, and
// writes the row offsets.

/// The column chunk unit `u` decodes.
fn unit_chunk(plan: &SparsePlan, u: usize) -> &LeafChunk {
    let r = &plan.row_groups[u / 2];
    if u % 2 == 0 { &r.indices } else { &r.values }
}

/// `(start, len)` in bytes of unit `u`'s slot in its output buffer (the
/// indices buffer for even units, the values buffer for odd ones).
fn unit_slot(plan: &SparsePlan, u: usize) -> (usize, usize) {
    let r = &plan.row_groups[u / 2];
    let elem = if u % 2 == 0 { 4 } else { plan.value_elem };
    (r.base as usize * elem, r.cap as usize * elem)
}

/// Decode unit `u` from its column chunk bytes `buf` into `out` (its slot).
fn decode_unit(plan: &SparsePlan, u: usize, buf: &[u8], out: &mut [u8]) -> DResult<LeafResult> {
    let r = &plan.row_groups[u / 2];
    if u % 2 == 0 {
        let res = decode_leaf::<4>(&r.indices, buf, plan.idx_levels, r.n_rows, out.as_chunks_mut::<4>().0, true)?;
        check_index_range(plan.index_dtype, &res)?;
        Ok(res)
    } else if plan.value_elem == 4 {
        decode_leaf::<4>(&r.values, buf, plan.val_levels, r.n_rows, out.as_chunks_mut::<4>().0, false)
    } else {
        decode_leaf::<2>(&r.values, buf, plan.val_levels, r.n_rows, out.as_chunks_mut::<2>().0, false)
    }
}

/// Refuse a narrow index type (8 / 16 bits, stored as 32-bit integers)
/// holding a value outside its range: pyarrow casts such a value to the
/// narrow type and gets a different number than the stored one, so neither
/// answer is safe to use.
fn check_index_range(index_dtype: &str, r: &LeafResult) -> DResult<()> {
    if r.written == 0 {
        return Ok(());
    }
    let ok = match index_dtype {
        "uint8" => r.max <= u8::MAX as u32,
        "uint16" => r.max <= u16::MAX as u32,
        "int8" => r.smin >= i8::MIN as i32 && r.smax <= i8::MAX as i32,
        "int16" => r.smin >= i16::MIN as i32 && r.smax <= i16::MAX as i32,
        _ => true,
    };
    if ok {
        Ok(())
    } else {
        unsupported(format!("an index does not fit its annotated type {index_dtype}"))
    }
}

/// Refuse output buffers that cannot hold the plan's CSR: `n_ptr` row
/// offsets, and indices / values buffers of `ind_bytes` / `val_bytes`.
fn check_outputs(plan: &SparsePlan, n_ptr: u64, ind_bytes: u64, val_bytes: u64) -> DResult<()> {
    let cap = plan.capacity();
    if n_ptr < plan.n_rows + 1 {
        return invalid(format!("indptr holds {n_ptr} entries, need {}", plan.n_rows + 1));
    }
    if ind_bytes < cap * 4 || val_bytes < cap * plan.value_elem as u64 {
        return invalid(format!("indices / values buffers must hold {cap} entries"));
    }
    Ok(())
}

/// The caller's row-offset buffer (n_rows + 1 entries).
pub enum Indptr<'a> {
    I32(&'a mut [i32]),
    I64(&'a mut [i64]),
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SparseResult {
    pub nnz: u64,
    /// Largest stored index bit pattern + 1 (as an unsigned 32-bit number);
    /// 0 with no nonzeros. Above 2^31 means an index outside [0, 2^31).
    pub n_cols: u64,
    /// Null struct rows (decoded as empty rows).
    pub null_rows: u64,
    /// Null indices / values lists in non-null rows (decoded as empty).
    pub null_lists: u64,
}

/// Combine every unit's result (`res[u]`, all units decoded into their
/// slots): check each row's two lists agree, pack the nonzeros from the
/// start (only needed when slots are upper bounds), and write `indptr`.
fn finish(
    plan: &SparsePlan,
    res: &[LeafResult],
    mut indptr: Indptr<'_>,
    indices: &mut [u8],
    values: &mut [u8],
) -> DResult<SparseResult> {
    let ve = plan.value_elem;
    let mut out = SparseResult::default();
    let mut max: Option<u32> = None;
    let mut at = 0u64; // actual base of the next row group
    for (g, p) in plan.row_groups.iter().enumerate() {
        let (ri, rv) = (&res[2 * g], &res[2 * g + 1]);
        if ri.offsets != rv.offsets {
            let row = ri
                .offsets
                .windows(2)
                .zip(rv.offsets.windows(2))
                .position(|(a, b)| a[1] - a[0] != b[1] - b[0])
                .unwrap_or(0) as u64;
            return invalid(format!(
                "row {}: indices and values lists differ in length",
                p.row_start + row
            ));
        }
        if plan.nnz_exact.is_some() && ri.written != p.cap {
            return unsupported("level histogram in the footer disagrees with the data");
        }
        if ri.written > 0 {
            max = Some(max.map_or(ri.max, |m| m.max(ri.max)));
        }
        // Close the gap left by an upper-bound slot.
        if at != p.base && ri.written > 0 {
            let (s, n) = (p.base as usize, ri.written as usize);
            indices.copy_within(s * 4..(s + n) * 4, at as usize * 4);
            values.copy_within(s * ve..(s + n) * ve, at as usize * ve);
        }
        let rows = p.row_start as usize..(p.row_start + p.n_rows) as usize;
        match &mut indptr {
            Indptr::I64(d) => {
                for (o, &v) in d[rows.start + 1..rows.end + 1].iter_mut().zip(&ri.offsets[1..]) {
                    *o = (at + v) as i64;
                }
            }
            Indptr::I32(d) => {
                if at + ri.written > i32::MAX as u64 {
                    return invalid(format!(
                        "more than {} nonzeros: too many for int32 row offsets",
                        i32::MAX
                    ));
                }
                for (o, &v) in d[rows.start + 1..rows.end + 1].iter_mut().zip(&ri.offsets[1..]) {
                    *o = (at + v) as i32;
                }
            }
        }
        at += ri.written;
        out.null_rows += ri.null_rows;
        out.null_lists += ri.null_lists + rv.null_lists;
    }
    match &mut indptr {
        Indptr::I64(d) => d[0] = 0,
        Indptr::I32(d) => d[0] = 0,
    }
    out.nnz = at;
    out.n_cols = max.map_or(0, |m| m as u64 + 1);
    Ok(out)
}

// ---------------------------------------------------------------------------
// Whole-file decode from an image
// ---------------------------------------------------------------------------

/// Decode `plan`'s column from `image` (the file's bytes, at least every
/// planned column chunk present at its file offset) into CSR:
/// `indptr` (n_rows + 1), `indices` (4 bytes each) and `values`
/// (`plan.value_elem` bytes each), the latter two holding at least
/// `plan.capacity()` entries. Up to `threads` units decode at once (0: all
/// cores). On error the buffers' contents are unspecified.
pub fn decode_sparse(
    plan: &SparsePlan,
    image: &[u8],
    indptr: Indptr<'_>,
    indices: &mut [u8],
    values: &mut [u8],
    threads: usize,
) -> DResult<SparseResult> {
    let cap = plan.capacity();
    let ve = plan.value_elem;
    let n_ptr = match &indptr {
        Indptr::I32(s) => s.len(),
        Indptr::I64(s) => s.len(),
    } as u64;
    check_outputs(plan, n_ptr, indices.len() as u64, values.len() as u64)?;
    for r in &plan.row_groups {
        for c in [&r.indices, &r.values] {
            if c.offset + c.len > image.len() as u64 {
                return invalid(format!("image of {} bytes lacks column chunk [{}, +{})", image.len(), c.offset, c.len));
            }
        }
    }

    // Disjoint output slots per unit, in unit order.
    let n_units = 2 * plan.row_groups.len();
    let mut slots: Vec<Mutex<Option<&mut [u8]>>> = Vec::with_capacity(n_units);
    {
        let (mut ri, mut rv) = (&mut indices[..(cap * 4) as usize], &mut values[..(cap * ve as u64) as usize]);
        for r in &plan.row_groups {
            let (a, b) = std::mem::take(&mut ri).split_at_mut(r.cap as usize * 4);
            let (c, d) = std::mem::take(&mut rv).split_at_mut(r.cap as usize * ve);
            ri = b;
            rv = d;
            slots.push(Mutex::new(Some(a)));
            slots.push(Mutex::new(Some(c)));
        }
    }
    let results: Vec<Mutex<Option<DResult<LeafResult>>>> = (0..n_units).map(|_| Mutex::new(None)).collect();
    let next = AtomicUsize::new(0);
    let failed = std::sync::atomic::AtomicBool::new(false);
    let work = || loop {
        let u = next.fetch_add(1, Ordering::Relaxed);
        if u >= n_units || failed.load(Ordering::Relaxed) {
            return;
        }
        let out = slots[u].lock().unwrap().take().unwrap();
        let c = unit_chunk(plan, u);
        let buf = &image[c.offset as usize..(c.offset + c.len) as usize];
        let r = decode_unit(plan, u, buf, out);
        if r.is_err() {
            failed.store(true, Ordering::Relaxed);
        }
        *results[u].lock().unwrap() = Some(r);
    };
    let threads = if threads == 0 {
        std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1)
    } else {
        threads
    }
    .min(n_units)
    .max(1);
    if threads == 1 {
        work();
    } else {
        std::thread::scope(|s| {
            for _ in 0..threads {
                s.spawn(&work);
            }
        });
    }
    drop(slots);

    // First real error in unit order (a unit skipped after a failure has no result).
    let mut res: Vec<LeafResult> = Vec::with_capacity(n_units);
    let mut skipped = false;
    for m in results {
        match m.into_inner().unwrap() {
            Some(Ok(r)) => res.push(r),
            Some(Err(e)) => return Err(e),
            None => skipped = true,
        }
    }
    if skipped {
        return corrupt("decode stopped without an error");
    }
    finish(plan, &res, indptr, indices, values)
}

// ---------------------------------------------------------------------------
// Fetch + decode, pipelined over column chunks
// ---------------------------------------------------------------------------

/// Read the footer of `url` (a HEAD, then one GET for the file tail; `size`
/// must match the HEAD if given) and plan decoding of sparse column
/// `column`. The plan is pinned to the object version the footer came from.
pub async fn plan_sparse_remote(
    f: &Fetcher,
    url: &str,
    column: &str,
    size: Option<u64>,
    use_histograms: bool,
    stop: Arc<AtomicBool>,
) -> DResult<SparsePlan> {
    let (footer, size, etag) = dense::fetch_footer(f, url, size, stop).await?;
    let mut plan = plan_sparse(&footer, column, size, use_histograms)?;
    plan.url = url.to_string();
    plan.etag = etag;
    Ok(plan)
}

/// Raw CSR destination of `read_sparse`. The caller keeps the memory alive
/// and unwritten by anyone else until `read_sparse` returns.
#[derive(Debug, Clone, Copy)]
pub struct CsrDest {
    /// Row offsets: `indptr_len` entries of int64 (`indptr_i64`) or int32.
    pub indptr: usize,
    pub indptr_len: usize,
    pub indptr_i64: bool,
    /// Nonzeros: 4-byte indices and `plan.value_elem`-byte values.
    pub indices: Dest,
    pub values: Dest,
}

/// Fetch ETag-pinned column chunks and decode directly into `dest`,
/// overlapping downloads and decoding with up to `in_flight` concurrent
/// downloads. Finalize row offsets and compact nonzeros after decoding.
///
/// On error, stop scheduling new work and wait for all active tasks to
/// finish before returning. Output contents are unspecified on failure.
pub async fn read_sparse(
    f: Arc<Fetcher>,
    plan: Arc<SparsePlan>,
    dest: CsrDest,
    in_flight: usize,
    stop: Arc<AtomicBool>,
    landed: Option<Arc<crate::core::Landed>>,
) -> DResult<SparseResult> {
    check_outputs(&plan, dest.indptr_len as u64, dest.indices.len, dest.values.len)?;
    let n_units = 2 * plan.row_groups.len();
    let units: Vec<(u64, u64)> = (0..n_units)
        .map(|u| {
            let c = unit_chunk(&plan, u);
            (c.offset, c.len)
        })
        .collect();

    let mut results: Vec<Option<LeafResult>> = (0..n_units).map(|_| None).collect();
    // (unit, error) of every real error; the lowest unit's is reported, so
    // the error does not depend on which chunk happened to finish first.
    let mut errors: Vec<(usize, DenseError)> = Vec::new();
    let p = plan.clone();
    let decode = move |u: usize, buf: &[u8], _scratch: &mut Vec<u8>| {
        let (off, len) = unit_slot(&p, u);
        let base = if u % 2 == 0 { dest.indices.addr } else { dest.values.addr };
        // SAFETY: unit slots are disjoint and lie inside the output buffers
        // (check_outputs: both hold capacity() entries, and the slots
        // partition [0, capacity())), only this unit writes this slot, and
        // every decode is joined before read_sparse returns.
        let out = unsafe { std::slice::from_raw_parts_mut((base + off) as *mut u8, len) };
        decode_unit(&p, u, buf, out)
    };
    run_units(&f, &plan.url, &plan.etag, &units, in_flight, &stop, landed.as_ref(), decode, |u, r| match r {
        Ok(Some(r)) => results[u] = Some(r),
        Ok(None) => {}
        Err(e) => {
            // One flag for the whole read: an error in any chunk (or the
            // caller) stops new chunks AND the parts already downloading.
            stop.store(true, Ordering::Relaxed);
            // A Cancelled part only echoes another error or the caller's stop.
            if !matches!(e, DenseError::Fetch(FetchError::Cancelled)) {
                errors.push((u, e));
            }
        }
    })
    .await;

    if let Some(i) = (0..errors.len()).min_by_key(|&i| errors[i].0) {
        return Err(errors.swap_remove(i).1);
    }
    if stop.load(Ordering::Relaxed) || results.iter().any(Option::is_none) {
        // Stopped from outside (or chunks never ran): not a complete read.
        return Err(DenseError::Fetch(FetchError::Cancelled));
    }
    let res: Vec<LeafResult> = results.into_iter().map(Option::unwrap).collect();
    tokio::task::spawn_blocking(move || {
        // SAFETY: every unit task has been joined, so nothing else writes
        // these buffers; their sizes were checked by check_outputs.
        let indices = unsafe { std::slice::from_raw_parts_mut(dest.indices.addr as *mut u8, dest.indices.len as usize) };
        let values = unsafe { std::slice::from_raw_parts_mut(dest.values.addr as *mut u8, dest.values.len as usize) };
        let indptr = if dest.indptr_i64 {
            Indptr::I64(unsafe { std::slice::from_raw_parts_mut(dest.indptr as *mut i64, dest.indptr_len) })
        } else {
            Indptr::I32(unsafe { std::slice::from_raw_parts_mut(dest.indptr as *mut i32, dest.indptr_len) })
        };
        finish(&plan, &res, indptr, indices, values)
    })
    .await
    .map_err(|e| DenseError::Corrupt(format!("finish task failed: {e}")))?
}

#[cfg(test)]
mod tests {
    use super::*;
    use parquet::basic::Compression;
    use parquet::file::metadata::{
        ColumnChunkMetaData, FileMetaData, ParquetMetaData, ParquetMetaDataWriter, RowGroupMetaData,
    };
    use parquet::schema::{parser::parse_message_type, types::SchemaDescriptor};
    use std::sync::Arc;

    /// One leaf's chunk in a hand-made footer: codec, data page offset,
    /// dictionary page offset, compressed size, number of values.
    type Chunk = (Compression, i64, Option<i64>, i64, i64);

    /// Footer bytes (no length or magic) of a sparse column whose row groups
    /// are `(num_rows, [indices chunk, values chunk])`.
    fn footer(rgs: &[(i64, [Chunk; 2])]) -> Vec<u8> {
        let schema = parse_message_type(
            "message schema { optional group s { \
               optional group indices (LIST) { repeated group list { optional int32 element (INTEGER(32,false)); } } \
               optional group values (LIST) { repeated group list { optional float element; } } } }",
        )
        .unwrap();
        let descr = Arc::new(SchemaDescriptor::new(Arc::new(schema)));
        let row_groups = rgs
            .iter()
            .map(|(rows, chunks)| {
                let cols = chunks
                    .iter()
                    .enumerate()
                    .map(|(i, &(codec, data, dict, size, n))| {
                        ColumnChunkMetaData::builder(descr.column(i))
                            .set_compression(codec)
                            .set_data_page_offset(data)
                            .set_dictionary_page_offset(dict)
                            .set_total_compressed_size(size)
                            .set_total_uncompressed_size(size)
                            .set_num_values(n)
                            .build()
                            .unwrap()
                    })
                    .collect();
                RowGroupMetaData::builder(descr.clone())
                    .set_num_rows(*rows)
                    .set_column_metadata(cols)
                    .build()
                    .unwrap()
            })
            .collect();
        let n: i64 = rgs.iter().map(|r| r.0).sum();
        let md = ParquetMetaData::new(FileMetaData::new(1, n, None, None, descr, None), row_groups);
        let mut buf = Vec::new();
        ParquetMetaDataWriter::new(&mut buf, &md).finish().unwrap();
        buf.truncate(buf.len() - 8);
        buf
    }

    const FILE: u64 = 1 << 20;
    const OK: Chunk = (Compression::SNAPPY, 4, None, 100, 10);

    fn plan(rgs: &[(i64, [Chunk; 2])]) -> DResult<SparsePlan> {
        plan_sparse(&footer(rgs), "s", FILE, true)
    }

    #[test]
    fn zero_row_groups_get_the_dense_chunk_checks() {
        let empty: Chunk = (Compression::SNAPPY, 0, None, 0, 0);
        let p = plan(&[(0, [empty, empty]), (5, [OK, (Compression::SNAPPY, 104, None, 100, 10)])]).unwrap();
        assert_eq!((p.n_rows, p.row_groups.len()), (5, 1));
        // a codec the decoder lacks, in a group with no rows
        let lzo: Chunk = (Compression::LZO, 0, None, 0, 0);
        assert!(matches!(plan(&[(0, [lzo, empty]), (5, [OK, OK])]), Err(DenseError::Unsupported(_))));
        // a chunk range outside the file / a negative dictionary page offset
        for bad in [(Compression::SNAPPY, FILE as i64, None, 10, 0), (Compression::SNAPPY, 0, Some(-1), 0, 0)] {
            assert!(matches!(plan(&[(0, [empty, bad]), (5, [OK, OK])]), Err(DenseError::Corrupt(_))), "{bad:?}");
        }
    }

    #[test]
    fn negative_dictionary_page_offset_refused() {
        let bad: Chunk = (Compression::SNAPPY, 4, Some(-4), 100, 10);
        assert!(matches!(plan(&[(5, [OK, bad])]), Err(DenseError::Corrupt(_))));
        assert!(matches!(plan(&[(5, [bad, OK])]), Err(DenseError::Corrupt(_))));
    }

    #[test]
    fn unpack_into_matches_unpack() {
        let bytes: Vec<u8> = (0..64u32).map(|i| (i.wrapping_mul(97) ^ 0x5a) as u8).collect();
        for bw in [1u32, 2, 3, 7, 13, 15, 17, 31, 32] {
            let n = bytes.len() * 8 / bw as usize;
            let mut got = vec![0u32; n];
            unpack_into(&bytes, bw, 0, &mut got);
            let want: Vec<u32> = (0..n).map(|k| unpack(&bytes, bw, k)).collect();
            assert_eq!(got, want, "bw {bw}");
            let mut tail = vec![0u32; n - 3];
            unpack_into(&bytes, bw, 3, &mut tail);
            assert_eq!(tail, want[3..], "bw {bw} offset");
        }
    }
}
