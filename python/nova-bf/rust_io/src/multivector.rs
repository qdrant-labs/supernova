//! Native Parquet decoder for multivector columns (`list<list<float>>`).
//! Decodes directly into caller-provided int64 document offsets and a
//! row-major token matrix of shape [tokens, dim].
//!
//! `decode_multivector` operates on previously fetched data, while
//! `read_multivector` overlaps column-chunk downloads and decoding.
//!
//! Page groups decode in parallel into disjoint output ranges determined
//! from page headers. Each page must start at a document boundary and
//! have a known null count, both verified during decoding.
//!
//! Preserves stored value bits, with optional FP16-to-FP32 conversion.
//! Null and empty documents are counted and represented as empty spans.
//! Invalid tokens, inconsistent token dimensions, and unsupported layouts
//! are rejected, allowing the caller to fall back to PyArrow.

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use parquet::basic::{ConvertedType, LogicalType, Repetition, Type as PhysicalType};
use parquet::file::metadata::ParquetMetaDataReader;
use tokio::sync::{Notify, Semaphore, SemaphorePermit};

use crate::core::{DecodeStats, Dest, FetchError, Fetcher};
use crate::dense::{
    self, decode_dict_stoppable, level_width, page_cap, parse_page_header, run_units, sized, take_levels,
    v1_levels_end, Codec, DResult, DenseError, Hybrid, PageHeader, Run, Thrift, ENC_PLAIN, ENC_PLAIN_DICTIONARY,
    ENC_RLE, ENC_RLE_DICTIONARY, PAGE_DATA, PAGE_DATA_V2, PAGE_DICT, PAGE_INDEX,
};
use crate::sparse::{self, annotated, expand_levels, leaf_chunk, list_levels, rep_of};

fn unsupported<T>(msg: impl Into<String>) -> DResult<T> {
    Err(DenseError::Unsupported(msg.into()))
}

fn corrupt<T>(msg: impl Into<String>) -> DResult<T> {
    Err(DenseError::Corrupt(msg.into()))
}

fn invalid<T>(msg: impl Into<String>) -> DResult<T> {
    Err(DenseError::Invalid(msg.into()))
}

fn cancelled<T>() -> DResult<T> {
    Err(DenseError::Fetch(FetchError::Cancelled))
}

/// Stored bytes of consecutive data pages one page group decodes (a group
/// is the unit of work handed to a decode thread).
const GROUP_BYTES: u64 = 16 << 20;

/// Definition-level thresholds of the leaf. A level `d` is: a null document
/// if `d < d_doc`, an empty document if `d < d_tok`, a value if
/// `d == max_def`; anything between `d_tok` and `max_def` (a null or empty
/// token, or a null value) is refused.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MvLevels {
    pub d_doc: i16,
    pub d_tok: i16,
    pub max_def: i16,
}

/// One row group's column chunk.
#[derive(Debug, Clone)]
pub struct MvChunk {
    /// File byte range of the chunk (dictionary page included).
    pub offset: u64,
    pub len: u64,
    /// Levels in the chunk: values plus one per null or empty document.
    pub num_values: u64,
    pub row_start: u64,
    pub n_rows: u64,
    pub codec: Codec,
    /// Where this chunk's values start in the output buffer, in values (the
    /// sum of earlier chunks' level counts: an upper bound on their values).
    pub value_base: u64,
}

/// Everything needed to decode one file's multivector column, from the footer.
#[derive(Debug, Clone)]
pub struct MultiVectorPlan {
    /// The object the footer was read from (empty for a plan made from
    /// footer bytes alone), and its ETag: every chunk read of the plan must
    /// match it, so a file rewritten mid-read is never stitched together.
    pub url: String,
    pub etag: Option<String>,
    pub column: String,
    pub n_rows: u64,
    /// Bytes per stored value: 4 (float32) or 2 (float16).
    pub value_elem: usize,
    pub levels: MvLevels,
    pub chunks: Vec<MvChunk>,
    /// Upper bound on the values (every level of every chunk): the values
    /// buffer must hold this many.
    pub value_bound: u64,
}

impl MultiVectorPlan {
    pub fn value_dtype(&self) -> &'static str {
        if self.value_elem == 2 { "float16" } else { "float32" }
    }

    pub fn column_bytes(&self) -> u64 {
        self.chunks.iter().map(|c| c.len).sum()
    }

    pub fn codec(&self) -> &'static str {
        self.chunks.first().map_or("uncompressed", |c| c.codec.name())
    }

    /// Bytes of the largest column chunk: the biggest staging buffer a
    /// pipelined read of this plan takes (0 with no chunks).
    pub fn max_chunk_bytes(&self) -> u64 {
        self.chunks.iter().map(|c| c.len).max().unwrap_or(0)
    }

    /// Column chunks a pipelined read fetches (one per non-empty row group).
    pub fn num_chunks(&self) -> usize {
        self.chunks.len()
    }

    /// Bytes per output value: 4 when widening float16, else as stored.
    pub fn out_elem(&self, widen: bool) -> usize {
        if widen { 4 } else { self.value_elem }
    }
}

// ---------------------------------------------------------------------------
// Footer -> plan
// ---------------------------------------------------------------------------

/// Plan decoding of top-level multivector column `column` from the raw
/// thrift footer (without its length and magic). Only the standard nested
/// list is accepted:
/// `group col (LIST) { repeated group r { group e (LIST) { repeated group r2 { leaf } } } }`
/// with a float32 or float16 leaf; each of `col`, `e` and the leaf may be
/// optional or required.
pub fn plan_multivector(footer: &[u8], column: &str, file_size: u64) -> DResult<MultiVectorPlan> {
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
    let bad = || unsupported::<MultiVectorPlan>(format!("{column} is not a standard nested list of lists of one primitive"));
    if !top.is_group() || rep_of(top) == Repetition::REPEATED || top.get_fields().len() != 1 {
        return bad();
    }
    let info = top.get_basic_info();
    let is_list = matches!(info.logical_type_ref(), Some(LogicalType::List))
        || (info.logical_type_ref().is_none() && info.converted_type() == ConvertedType::LIST);
    if !is_list {
        return bad();
    }
    let r = &top.get_fields()[0];
    if !r.is_group()
        || rep_of(r) != Repetition::REPEATED
        || annotated(r)
        || r.get_fields().len() != 1
        || r.name() == "array"
        || r.name() == format!("{column}_tuple")
    {
        return bad();
    }
    let d_doc = (rep_of(top) == Repetition::OPTIONAL) as i16;
    let d_tok = d_doc + 1;
    let inner = list_levels(d_tok, &r.get_fields()[0], column)?;
    let levels = MvLevels { d_doc, d_tok, max_def: inner.max_def };

    let leaves: Vec<usize> = (0..schema.num_columns())
        .filter(|&i| schema.column(i).path().parts().first().map(String::as_str) == Some(column))
        .collect();
    if leaves.len() != 1 {
        return unsupported(format!("{column} has {} leaves", leaves.len()));
    }
    let leaf = leaves[0];
    let cd = schema.column(leaf);
    if cd.max_rep_level() != 2 || cd.max_def_level() != levels.max_def {
        return unsupported(format!("leaf {} has levels rep {} def {}", cd.path(), cd.max_rep_level(), cd.max_def_level()));
    }
    let value_elem = match cd.physical_type() {
        PhysicalType::FLOAT if cd.logical_type_ref().is_none() => 4usize,
        PhysicalType::FIXED_LEN_BYTE_ARRAY
            if cd.type_length() == 2 && matches!(cd.logical_type_ref(), Some(LogicalType::Float16)) =>
        {
            2usize
        }
        t => return unsupported(format!("value type {t:?} (logical {:?}); only float32 / float16", cd.logical_type_ref())),
    };

    // The same footer checks the column fetch path applies.
    dense::chunk_spans(footer, &[leaf])?;

    let ovf = || DenseError::Corrupt("counts in the footer overflow".into());
    let mut chunks = Vec::with_capacity(md.num_row_groups());
    let (mut row_start, mut bound) = (0u64, 0u64);
    for rg in md.row_groups() {
        if rg.num_rows() < 0 {
            return corrupt("negative count in footer");
        }
        let n_rows = rg.num_rows() as u64;
        let cc = rg.column(leaf);
        sparse::check_chunk(cc, file_size)?;
        if n_rows == 0 {
            if cc.num_values() != 0 {
                return corrupt("row group with 0 rows holds values");
            }
            continue;
        }
        let c = leaf_chunk(cc, file_size)?;
        chunks.push(MvChunk {
            offset: c.offset,
            len: c.len,
            num_values: c.num_values,
            row_start,
            n_rows,
            codec: c.codec,
            value_base: bound,
        });
        bound = bound.checked_add(c.num_values).ok_or_else(ovf)?;
        row_start = row_start.checked_add(n_rows).ok_or_else(ovf)?;
    }
    if bound > isize::MAX as u64 / 4 {
        return corrupt("value count in footer too large");
    }
    Ok(MultiVectorPlan {
        url: String::new(),
        etag: None,
        column: column.to_string(),
        n_rows: row_start,
        value_elem,
        levels,
        chunks,
        value_bound: bound,
    })
}

// ---------------------------------------------------------------------------
// Header walk (step A)
// ---------------------------------------------------------------------------

/// `statistics.null_count` of a v1 data page's header (the header bytes at
/// the start of `b`), or None when the header carries none. Only reads; the
/// header was already validated by `parse_page_header`.
fn page_stat_nulls(b: &[u8]) -> DResult<Option<i64>> {
    let mut t = Thrift { b, pos: 0 };
    let mut last = 0i16;
    let mut found = None;
    while let Some((id, ty)) = t.field(&mut last)? {
        if id == 5 && ty == 12 {
            // DataPageHeader
            let mut l = 0i16;
            while let Some((fid, fty)) = t.field(&mut l)? {
                if fid == 5 && fty == 12 {
                    // Statistics
                    let mut ls = 0i16;
                    while let Some((sid, sty)) = t.field(&mut ls)? {
                        if sid == 3 && sty == 6 {
                            found = Some(t.zigzag()?);
                        } else {
                            t.skip(sty, 2)?;
                        }
                    }
                } else {
                    t.skip(fty, 1)?;
                }
            }
        } else {
            t.skip(ty, 0)?;
        }
    }
    Ok(found)
}

/// One data page found by the header walk.
#[derive(Debug, Clone)]
struct PageInfo {
    /// The page's body in the chunk's bytes.
    body: (usize, usize),
    h: PageHeader,
    /// Null count from the header (missing documents in the page).
    nulls: u64,
    /// Values before this page in the chunk.
    base: u64,
}

impl PageInfo {
    fn values(&self) -> u64 {
        self.h.num_values as u64 - self.nulls
    }
}

/// What the header walk of one column chunk found.
struct Walked {
    pages: Vec<PageInfo>,
    /// The dictionary, already in the output's element size.
    dict: Option<Vec<u8>>,
    /// Values the chunk holds (the sum of its pages' values).
    values: u64,
}

/// float16 bits -> float32 bits (exact; a NaN keeps its payload).
#[inline]
fn f16_to_f32_bits(h: u16) -> u32 {
    let sign = ((h & 0x8000) as u32) << 16;
    let exp = ((h >> 10) & 0x1f) as u32;
    let man = (h & 0x3ff) as u32;
    match exp {
        0 if man == 0 => sign,
        0 => {
            // subnormal: man * 2^-24, normalised
            let p = 31 - man.leading_zeros();
            sign | ((p + 103) << 23) | ((man << (23 - p)) & 0x7f_ffff)
        }
        0x1f => sign | 0x7f80_0000 | (man << 13),
        _ => sign | ((exp + 112) << 23) | (man << 13),
    }
}

/// Widen little-endian float16 values in `src` into float32 values in `dst`.
fn widen_into(src: &[u8], dst: &mut [u8]) {
    let (s, _) = src.as_chunks::<2>();
    let (d, _) = dst.as_chunks_mut::<4>();
    for (o, i) in d.iter_mut().zip(s) {
        *o = f16_to_f32_bits(u16::from_le_bytes(*i)).to_le_bytes();
    }
}

/// Walk the page headers of one column chunk (`buf`): record every data
/// page's range, level and null counts and its value base, decode the
/// dictionary page (only ahead of every data page; one per chunk), and apply
/// the empty-page and trailing-page rules of the sparse decoder.
fn header_walk(chunk: &MvChunk, buf: &[u8], elem: usize, widen: bool) -> DResult<Walked> {
    let total = chunk.num_values;
    let mut pages = Vec::new();
    let mut dict: Option<Vec<u8>> = None;
    let (mut pos, mut done, mut vbase) = (0usize, 0u64, 0u64);
    let mut prev_nonempty_data = false;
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
        let header = &buf[pos..body_start];
        let body = &buf[body_start..body_end];
        pos = body_end;
        match h.page_type {
            PAGE_DICT => {
                prev_nonempty_data = false;
                if dict.is_some() {
                    return corrupt("two dictionary pages in one column chunk");
                }
                // Pages decode after the walk, so a dictionary that comes after a
                // data page would be applied to the pages before it. Only a
                // dictionary ahead of every data page is read; pyarrow decides
                // anything else.
                if !pages.is_empty() {
                    return unsupported("dictionary page after a data page");
                }
                if h.encoding != ENC_PLAIN && h.encoding != ENC_PLAIN_DICTIONARY {
                    return unsupported(format!("dictionary page encoding {}", h.encoding));
                }
                let usize_u = h.uncompressed as usize;
                if usize_u as u64 > total.saturating_mul(elem as u64).max(64) {
                    return unsupported("dictionary page larger than its column chunk's values");
                }
                let mut d = Vec::new();
                chunk.codec.decompress_vec(body, usize_u, &mut d)?;
                if d.len() != h.num_values as usize * elem {
                    return corrupt("dictionary page size does not match its value count");
                }
                if widen && elem == 2 {
                    let mut w = Vec::new();
                    sized(&mut w, d.len() * 2)?;
                    widen_into(&d, &mut w);
                    d = w;
                }
                dict = Some(d);
            }
            PAGE_INDEX => prev_nonempty_data = false,
            PAGE_DATA | PAGE_DATA_V2 => {
                let n = h.num_values as u64;
                if n == 0 && !prev_nonempty_data {
                    return unsupported("empty data page where pyarrow may drop or reject data");
                }
                prev_nonempty_data = n > 0;
                if done + n > total {
                    return corrupt("pages hold more levels than the column chunk");
                }
                if h.page_type == PAGE_DATA && (h.rep_encoding != ENC_RLE || h.def_encoding != ENC_RLE) {
                    return unsupported("BIT_PACKED (deprecated) level encoding");
                }
                let nulls = if h.page_type == PAGE_DATA_V2 {
                    h.num_nulls as i64
                } else {
                    page_stat_nulls(header)?.unwrap_or(0)
                };
                if nulls < 0 || nulls as u64 > n {
                    return unsupported(format!("page null count {nulls} for {n} levels"));
                }
                let p = PageInfo { body: (body_start, body_end), h, nulls: nulls as u64, base: vbase };
                vbase += p.values();
                done += n;
                pages.push(p);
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
    Ok(Walked { pages, dict, values: vbase })
}

// ---------------------------------------------------------------------------
// Page decode (step B)
// ---------------------------------------------------------------------------

/// Documents and tokens of the pages one group decodes, in page order.
#[derive(Debug, Default)]
struct GroupOut {
    /// Tokens of every document the group's pages hold.
    counts: Vec<u64>,
    /// Width of every token seen (None: no token).
    dim: Option<u64>,
    null_docs: u64,
    empty_docs: u64,
}

/// Running state of one page's level walk.
struct LevelWalk<'a> {
    out: &'a mut GroupOut,
    /// A document is open (its tokens are being counted).
    open: bool,
    /// Tokens of the open document; values of the open token (0: none open).
    tok: u64,
    width: u64,
    /// Values seen in the page.
    values: u64,
}

impl<'a> LevelWalk<'a> {
    fn new(out: &'a mut GroupOut) -> Self {
        Self { out, open: false, tok: 0, width: 0, values: 0 }
    }

    #[inline]
    fn close_token(&mut self) -> DResult<()> {
        if self.width > 0 {
            match self.out.dim {
                None => self.out.dim = Some(self.width),
                Some(d) if d != self.width => {
                    return unsupported(format!("token vectors of different widths ({d} and {})", self.width));
                }
                _ => {}
            }
            self.width = 0;
        }
        Ok(())
    }

    #[inline]
    fn close_doc(&mut self) -> DResult<()> {
        if self.open {
            self.close_token()?;
            self.out.counts.push(self.tok);
            self.open = false;
        }
        Ok(())
    }

    /// A value with repetition level `r`.
    #[inline]
    fn value(&mut self, r: u32) -> DResult<()> {
        match r {
            0 => {
                self.close_doc()?;
                self.open = true;
                self.tok = 1;
                self.width = 1;
            }
            1 | 2 if !self.open => return corrupt("a token continues a missing document"),
            1 => {
                self.close_token()?;
                self.tok += 1;
                self.width = 1;
            }
            2 => self.width += 1,
            _ => return corrupt(format!("repetition level {r}")),
        }
        self.values += 1;
        Ok(())
    }

    /// `c` values with repetition level `r` (an RLE run).
    #[inline]
    fn values_run(&mut self, r: u32, c: usize) -> DResult<()> {
        if r == 2 && self.open {
            self.width += c as u64;
            self.values += c as u64;
            return Ok(());
        }
        for _ in 0..c {
            self.value(r)?;
        }
        Ok(())
    }

    /// Levels of a page whose definition levels are all `max_def`: every
    /// level is a value, so only the repetition levels matter.
    fn all_present(&mut self, rep: &[u8], n: usize, stop: &AtomicBool) -> DResult<()> {
        let mut h = Hybrid::with_strict(rep, 2, true)?;
        let mut seen = 0usize;
        let mut tick = 0u32;
        while seen < n {
            tick = tick.wrapping_add(1);
            if tick & 0xFFF == 0 && stop.load(Ordering::Relaxed) {
                return cancelled();
            }
            match h.next_run()? {
                None => return corrupt(format!("repetition levels end after {seen} of {n}")),
                Some(Run::Rle { value, count }) => {
                    let c = count.min(n - seen);
                    if seen == 0 && value != 0 {
                        return unsupported("a page starts mid-document");
                    }
                    self.values_run(value, c)?;
                    seen += c;
                }
                Some(Run::Packed { bytes, count }) => {
                    let c = count.min(n - seen);
                    for k in 0..c {
                        let r = ((bytes[k >> 2] >> ((k & 3) * 2)) & 3) as u32;
                        if seen == 0 && k == 0 && r != 0 {
                            return unsupported("a page starts mid-document");
                        }
                        self.value(r)?;
                    }
                    seen += c;
                }
            }
        }
        Ok(())
    }

    /// Levels of a page holding a missing document (or anything else whose
    /// definition levels are not all `max_def`).
    fn general(&mut self, reps: &[u8], defs: &[u8], lv: MvLevels) -> DResult<()> {
        if reps.first().is_some_and(|&r| r != 0) {
            return unsupported("a page starts mid-document");
        }
        for (&r, &d) in reps.iter().zip(defs) {
            let d = d as i16;
            if d > lv.max_def {
                return corrupt(format!("definition level {d} above the maximum {}", lv.max_def));
            }
            if d == lv.max_def {
                self.value(r as u32)?;
            } else if d >= lv.d_tok {
                return unsupported("a null or empty token, or a null value, in a multivector column");
            } else {
                if r != 0 {
                    return corrupt("a missing document continues a document");
                }
                self.close_doc()?;
                self.out.counts.push(0);
                if d < lv.d_doc {
                    self.out.null_docs += 1;
                } else {
                    self.out.empty_docs += 1;
                }
            }
        }
        Ok(())
    }
}

/// What a page group decodes with (shared by every group of a chunk).
struct ChunkCtx<'a> {
    chunk: &'a MvChunk,
    buf: &'a [u8],
    levels: MvLevels,
    elem: usize,
    widen: bool,
    dict: Option<&'a [u8]>,
    stop: &'a AtomicBool,
    stats: &'a DecodeStats,
}

/// Decode pages `pages` (consecutive, `pages[0].base` first) into `out`,
/// the group's slice of the output: exactly its pages' values.
fn decode_group(cx: &ChunkCtx<'_>, pages: &[PageInfo], out: &mut [u8], scratch: &mut Vec<u8>) -> DResult<GroupOut> {
    let (elem, oe) = (cx.elem, if cx.widen { 4 } else { cx.elem });
    let def_bw = level_width(cx.levels.max_def);
    let g0 = pages[0].base;
    let mut res = GroupOut::default();
    let (mut reps, mut defs) = (Vec::new(), Vec::new());
    for p in pages {
        if cx.stop.load(Ordering::Relaxed) {
            return cancelled();
        }
        let h = &p.h;
        let body = &cx.buf[p.body.0..p.body.1];
        let n = h.num_values as usize;
        let nv = p.values() as usize;
        let usize_u = h.uncompressed as usize;
        let codec = cx.chunk.codec;
        let (dst_start, dst_end) = ((p.base - g0) as usize * oe, (p.base - g0) as usize * oe + nv * oe);
        let plain_same = h.encoding == ENC_PLAIN && oe == elem;
        // PLAIN values already decompressed into their place in `out`.
        let mut in_place = false;
        let (rep, def, values): (&[u8], &[u8], &[u8]);
        if h.page_type == PAGE_DATA {
            let page: &[u8] = if codec == Codec::Uncompressed {
                if body.len() != usize_u {
                    return corrupt("uncompressed page size mismatch");
                }
                body
            } else {
                if usize_u > page_cap(n, elem) {
                    return unsupported(format!("page claims {usize_u} bytes for {n} levels"));
                }
                // [levels][values]: with PLAIN values that are the page's
                // last nv*elem bytes and output of this group already written
                // before the page that can hold the levels, decompress the
                // whole page so its values land in place, then swap the level
                // bytes out (into scratch) and the earlier output back in.
                let lead = usize_u.checked_sub(nv * elem);
                let fits = codec.writes_in_place() && plain_same && lead.is_some_and(|l| l <= dst_start);
                if fits {
                    let lead = lead.unwrap();
                    sized(scratch, lead)?;
                    let region = &mut out[dst_start - lead..dst_end];
                    scratch.copy_from_slice(&region[..lead]);
                    codec.decompress_into(body, region)?;
                    region[..lead].swap_with_slice(&mut scratch[..]);
                    // Only when the level streams end exactly where the values
                    // begin is this the page's real layout; else decode the
                    // page whole, so any error is reported as for any page.
                    if v1_levels_end(scratch, true) == Some(lead) {
                        in_place = true;
                    } else {
                        codec.decompress_vec(body, usize_u, scratch)?;
                    }
                } else {
                    codec.decompress_vec(body, usize_u, scratch)?;
                }
                &scratch[..]
            };
            let mut q = 0usize;
            let (rs, re) = take_levels(page, &mut q)?;
            let (ds, de) = take_levels(page, &mut q)?;
            rep = &page[rs..re];
            def = &page[ds..de];
            values = if in_place { &[] } else { &page[q..] };
        } else {
            let (rl, dl) = (h.rep_len as usize, h.def_len as usize);
            if rl + dl > body.len() || rl + dl > usize_u {
                return corrupt("v2 levels run past the page");
            }
            rep = &body[..rl];
            def = &body[rl..rl + dl];
            let vbody = &body[rl + dl..];
            let vlen = usize_u - rl - dl;
            values = if !h.is_compressed || codec == Codec::Uncompressed {
                if vbody.len() != vlen {
                    return corrupt("v2 values size mismatch");
                }
                vbody
            } else {
                if vlen > page_cap(n, elem) {
                    return unsupported(format!("page claims {vlen} value bytes for {n} levels"));
                }
                if codec.writes_in_place() && plain_same && vlen == nv * elem {
                    codec.decompress_into(vbody, &mut out[dst_start..dst_end])?;
                    in_place = true;
                    &[]
                } else {
                    codec.decompress_vec(vbody, vlen, scratch)?;
                    &scratch[..]
                }
            };
        }

        // Levels -> documents and tokens; count the page's values.
        let mut w = LevelWalk::new(&mut res);
        let mut dh = Hybrid::with_strict(def, def_bw, true)?;
        let all = n == 0
            || matches!(dh.next_run()?, Some(Run::Rle { value, count })
                        if value as i16 == cx.levels.max_def && count >= n);
        if all {
            w.all_present(rep, n, cx.stop)?;
        } else {
            expand_levels(rep, 2, n, &mut reps)?;
            expand_levels(def, def_bw, n, &mut defs)?;
            w.general(&reps, &defs, cx.levels)?;
            DecodeStats::add(&cx.stats.mv_pages_general, 1);
        }
        w.close_doc()?;
        if w.values != nv as u64 {
            return unsupported(format!(
                "page null count missing or wrong: {} values in a page of {n} levels and {} nulls",
                w.values, p.nulls
            ));
        }

        let dst = &mut out[dst_start..dst_end];
        match h.encoding {
            ENC_PLAIN if in_place => {}
            ENC_PLAIN => {
                if values.len() != nv * elem {
                    return corrupt(format!("PLAIN page holds {} value bytes for {nv} values", values.len()));
                }
                if oe == elem {
                    dst.copy_from_slice(values);
                } else {
                    widen_into(values, dst);
                }
            }
            ENC_PLAIN_DICTIONARY | ENC_RLE_DICTIONARY => {
                let d = cx.dict.ok_or_else(|| {
                    DenseError::Corrupt("dictionary-encoded page without a dictionary page".into())
                })?;
                if nv > 0 {
                    decode_dict_stoppable(values, d, oe, nv, dst, cx.stop)?;
                }
                DecodeStats::add(&cx.stats.dict_pages, 1);
                DecodeStats::add(&cx.stats.dict_values, nv as u64);
            }
            e => return unsupported(format!("value encoding {e}")),
        }
        DecodeStats::add(&cx.stats.mv_pages, 1);
        DecodeStats::add(
            if in_place {
                &cx.stats.pages_in_place
            } else if codec == Codec::Uncompressed || (h.page_type == PAGE_DATA_V2 && !h.is_compressed) {
                &cx.stats.pages_uncompressed
            } else {
                &cx.stats.pages_via_scratch
            },
            1,
        );
    }
    Ok(res)
}

// ---------------------------------------------------------------------------
// Page groups in parallel
// ---------------------------------------------------------------------------

/// Counts one running page group in `DecodeStats` while alive.
struct GroupRunning<'a>(&'a DecodeStats);

impl<'a> GroupRunning<'a> {
    fn start(st: &'a DecodeStats) -> Self {
        let now = st.page_decodes_running.fetch_add(1, Ordering::Relaxed) + 1;
        st.peak_page_decodes.fetch_max(now, Ordering::Relaxed);
        Self(st)
    }
}

impl Drop for GroupRunning<'_> {
    fn drop(&mut self) {
        self.0.page_decodes_running.fetch_sub(1, Ordering::Relaxed);
    }
}

/// A decode permit for a helper thread, or None once the calling thread has
/// taken every group (`exhausted`, announced on `wake`).
async fn permit_or_done<'a>(sem: &'a Semaphore, exhausted: &AtomicBool, wake: &Notify) -> Option<SemaphorePermit<'a>> {
    let notified = wake.notified();
    tokio::pin!(notified);
    // Registered before the flag is read, so the announcement is not missed.
    notified.as_mut().enable();
    if exhausted.load(Ordering::Acquire) {
        return None;
    }
    tokio::select! {
        biased;
        _ = &mut notified => None,
        p = sem.acquire() => p.ok(),
    }
}

/// Run `work(g)` for every group `g < n`, on the calling thread and up to
/// `threads - 1` helper threads, stopping new groups after the first error.
/// With `permits`, a helper holds one permit per group it runs (the calling
/// thread already holds one), so the decodes running across every read stay
/// within the fetcher's decode threads; helpers that find no permit before
/// the calling thread has taken the last group simply end. Returns each
/// group's result (None for a group skipped after an error).
fn run_groups<T: Send>(
    n: usize,
    threads: usize,
    permits: Option<&Semaphore>,
    stats: &DecodeStats,
    work: impl Fn(usize) -> DResult<T> + Sync,
) -> Vec<Option<DResult<T>>> {
    let results: Vec<Mutex<Option<DResult<T>>>> = (0..n).map(|_| Mutex::new(None)).collect();
    let next = AtomicUsize::new(0);
    let failed = AtomicBool::new(false);
    let exhausted = AtomicBool::new(false);
    let wake = Notify::new();
    let take = || {
        if failed.load(Ordering::Relaxed) {
            return None;
        }
        let g = next.fetch_add(1, Ordering::Relaxed);
        (g < n).then_some(g)
    };
    let run = |g: usize| {
        let _running = GroupRunning::start(stats);
        let r = work(g);
        if r.is_err() {
            failed.store(true, Ordering::Relaxed);
        }
        *results[g].lock().unwrap() = Some(r);
    };
    let helpers = threads.min(n).saturating_sub(1);
    if helpers == 0 {
        while let Some(g) = take() {
            run(g);
        }
    } else {
        std::thread::scope(|s| {
            for _ in 0..helpers {
                s.spawn(|| loop {
                    if exhausted.load(Ordering::Acquire) || failed.load(Ordering::Relaxed) {
                        return;
                    }
                    let permit = match permits {
                        None => None,
                        Some(sem) => match futures::executor::block_on(permit_or_done(sem, &exhausted, &wake)) {
                            Some(p) => Some(p),
                            None => return,
                        },
                    };
                    let Some(g) = take() else { return };
                    run(g);
                    drop(permit);
                });
            }
            while let Some(g) = take() {
                run(g);
            }
            exhausted.store(true, Ordering::Release);
            wake.notify_waiters();
        });
    }
    results.into_iter().map(|m| m.into_inner().unwrap()).collect()
}

/// What one column chunk decoded to.
#[derive(Debug, Default)]
struct ChunkResult {
    /// Tokens of each of the chunk's documents.
    counts: Vec<u64>,
    /// Values written from the start of the chunk's slot.
    written: u64,
    dim: Option<u64>,
    null_docs: u64,
    empty_docs: u64,
}

/// Decode one column chunk (`buf`) into `out`, its slot of the values
/// buffer (`chunk.num_values` output elements), its page groups (of about
/// `group_bytes` stored bytes) on up to `threads` threads.
#[allow(clippy::too_many_arguments)]
fn decode_chunk(
    plan: &MultiVectorPlan,
    chunk: &MvChunk,
    buf: &[u8],
    out: &mut [u8],
    widen: bool,
    group_bytes: u64,
    threads: usize,
    permits: Option<&Semaphore>,
    stop: &AtomicBool,
    stats: &DecodeStats,
) -> DResult<ChunkResult> {
    let elem = plan.value_elem;
    let oe = plan.out_elem(widen);
    let w = header_walk(chunk, buf, elem, widen)?;
    // Consecutive pages of about `group_bytes` stored bytes each.
    let mut groups: Vec<(usize, usize)> = Vec::new();
    let (mut first, mut acc) = (0usize, 0u64);
    for (i, p) in w.pages.iter().enumerate() {
        acc += (p.body.1 - p.body.0) as u64;
        if acc >= group_bytes || i + 1 == w.pages.len() {
            groups.push((first, i + 1));
            first = i + 1;
            acc = 0;
        }
    }
    // Disjoint output slices, one per group.
    let mut slots: Vec<Mutex<Option<&mut [u8]>>> = Vec::with_capacity(groups.len());
    {
        let mut rest = &mut out[..w.values as usize * oe];
        for &(a, b) in &groups {
            let v: u64 = w.pages[a..b].iter().map(PageInfo::values).sum();
            let (s, r) = std::mem::take(&mut rest).split_at_mut(v as usize * oe);
            slots.push(Mutex::new(Some(s)));
            rest = r;
        }
    }
    let cx = ChunkCtx { chunk, buf, levels: plan.levels, elem, widen, dict: w.dict.as_deref(), stop, stats };
    let results = run_groups(groups.len(), threads, permits, stats, |g| {
        let (a, b) = groups[g];
        let out = slots[g].lock().unwrap().take().unwrap();
        let mut scratch = Vec::new();
        decode_group(&cx, &w.pages[a..b], out, &mut scratch)
    });

    let mut res = ChunkResult { written: w.values, ..Default::default() };
    let mut skipped = false;
    for r in results {
        match r {
            Some(Ok(g)) => {
                match (res.dim, g.dim) {
                    (Some(a), Some(b)) if a != b => {
                        return unsupported(format!("token vectors of different widths ({a} and {b})"));
                    }
                    (None, d) => res.dim = d,
                    _ => {}
                }
                res.counts.extend_from_slice(&g.counts);
                res.null_docs += g.null_docs;
                res.empty_docs += g.empty_docs;
            }
            Some(Err(e)) => return Err(e),
            None => skipped = true,
        }
    }
    if skipped {
        return corrupt("decode stopped without an error");
    }
    if res.counts.len() as u64 != chunk.n_rows {
        return corrupt(format!("column chunk holds {} rows, footer says {}", res.counts.len(), chunk.n_rows));
    }
    let tokens: u64 = res.counts.iter().sum();
    if tokens * res.dim.unwrap_or(0) != res.written {
        return corrupt("token count and value count disagree");
    }
    Ok(res)
}

// ---------------------------------------------------------------------------
// Stitch across chunks
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct MvResult {
    pub n_tok: u64,
    /// Token width; 0 when the file has no tokens.
    pub dim: u64,
    pub null_docs: u64,
    pub empty_docs: u64,
}

/// Refuse output buffers that cannot hold the plan's result: `n_off`
/// offsets and `val_bytes` bytes of values.
fn check_outputs(plan: &MultiVectorPlan, n_off: u64, val_bytes: u64, widen: bool) -> DResult<()> {
    if n_off < plan.n_rows + 1 {
        return invalid(format!("offsets hold {n_off} entries, need {}", plan.n_rows + 1));
    }
    let need = plan.value_bound * plan.out_elem(widen) as u64;
    if val_bytes < need {
        return invalid(format!("values buffer of {val_bytes} bytes, need {need}"));
    }
    Ok(())
}

/// Combine the chunks' results (every chunk decoded into its slot): check
/// the token width agrees, pack the values from the start (only needed when
/// an earlier chunk held missing documents), and write the offsets.
fn finish(
    plan: &MultiVectorPlan,
    res: &[ChunkResult],
    offsets: &mut [i64],
    values: &mut [u8],
    oe: usize,
) -> DResult<MvResult> {
    let mut out = MvResult::default();
    let mut dim: Option<u64> = None;
    let (mut at, mut tok) = (0u64, 0u64);
    for (c, r) in plan.chunks.iter().zip(res) {
        match (dim, r.dim) {
            (Some(a), Some(b)) if a != b => {
                return unsupported(format!("token vectors of different widths ({a} and {b}) across row groups"));
            }
            (None, d) => dim = d,
            _ => {}
        }
        if at != c.value_base && r.written > 0 {
            let (s, n) = (c.value_base as usize, r.written as usize);
            values.copy_within(s * oe..(s + n) * oe, at as usize * oe);
        }
        let row = c.row_start as usize;
        for (o, &k) in offsets[row + 1..row + 1 + r.counts.len()].iter_mut().zip(&r.counts) {
            tok += k;
            *o = tok as i64;
        }
        at += r.written;
        out.null_docs += r.null_docs;
        out.empty_docs += r.empty_docs;
    }
    offsets[0] = 0;
    out.n_tok = tok;
    out.dim = dim.unwrap_or(0);
    if out.n_tok * out.dim != at {
        return corrupt("token count and value count disagree");
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// Whole-file decode from an image
// ---------------------------------------------------------------------------

/// Decode `plan`'s column from `image` (the file's bytes, at least every
/// planned column chunk present at its file offset) into `offsets`
/// (`n_rows + 1`) and `values` (at least `plan.value_bound` output
/// elements; tokens are packed from the start). Chunks decode one after the
/// other, each on up to `threads` threads (0: all cores). On error the
/// buffers' contents are unspecified.
pub fn decode_multivector(
    plan: &MultiVectorPlan,
    image: &[u8],
    offsets: &mut [i64],
    values: &mut [u8],
    widen: bool,
    threads: usize,
) -> DResult<MvResult> {
    check_outputs(plan, offsets.len() as u64, values.len() as u64, widen)?;
    for c in &plan.chunks {
        if c.offset + c.len > image.len() as u64 {
            return invalid(format!("image of {} bytes lacks column chunk [{}, +{})", image.len(), c.offset, c.len));
        }
    }
    let threads = if threads == 0 { std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1) } else { threads };
    let oe = plan.out_elem(widen);
    let stop = AtomicBool::new(false);
    let stats = DecodeStats::default();
    let mut res = Vec::with_capacity(plan.chunks.len());
    for c in &plan.chunks {
        let buf = &image[c.offset as usize..(c.offset + c.len) as usize];
        let slot = &mut values[c.value_base as usize * oe..(c.value_base + c.num_values) as usize * oe];
        res.push(decode_chunk(plan, c, buf, slot, widen, GROUP_BYTES, threads, None, &stop, &stats)?);
    }
    finish(plan, &res, offsets, values, oe)
}

// ---------------------------------------------------------------------------
// Fetch + decode, pipelined over column chunks
// ---------------------------------------------------------------------------

/// Read the footer of `url` (a HEAD, then one GET for the file tail; `size`
/// must match the HEAD if given) and plan decoding of multivector column
/// `column`. The plan is pinned to the object version the footer came from.
pub async fn plan_multivector_remote(
    f: &Fetcher,
    url: &str,
    column: &str,
    size: Option<u64>,
    stop: Arc<AtomicBool>,
) -> DResult<MultiVectorPlan> {
    let (footer, size, etag) = dense::fetch_footer(f, url, size, stop).await?;
    let mut plan = plan_multivector(&footer, column, size)?;
    plan.url = url.to_string();
    plan.etag = etag;
    Ok(plan)
}

/// Raw destination of `read_multivector`. The caller keeps the memory alive
/// and unwritten by anyone else until `read_multivector` returns.
#[derive(Debug, Clone, Copy)]
pub struct MvDest {
    /// `offsets_len` int64 document offsets.
    pub offsets: usize,
    pub offsets_len: usize,
    pub values: Dest,
}

/// Fetch the plan's ETag-pinned column chunks and decode each into `dest`
/// as soon as it lands, up to `in_flight` chunks downloading at once (the
/// pipeline of `dense::run_units`). A chunk's page groups decode on the
/// thread that holds its decode permit plus helper threads, each holding a
/// permit of its own. Offsets are written and values packed once every
/// chunk has decoded.
///
/// On error, stop scheduling new work and wait for all active tasks to
/// finish before returning. Output contents are unspecified on failure.
pub async fn read_multivector(
    f: Arc<Fetcher>,
    plan: Arc<MultiVectorPlan>,
    dest: MvDest,
    in_flight: usize,
    widen: bool,
    stop: Arc<AtomicBool>,
    landed: Option<Arc<crate::core::Landed>>,
) -> DResult<MvResult> {
    check_outputs(&plan, dest.offsets_len as u64, dest.values.len, widen)?;
    let units: Vec<(u64, u64)> = plan.chunks.iter().map(|c| (c.offset, c.len)).collect();
    let oe = plan.out_elem(widen);
    let mut results: Vec<Option<ChunkResult>> = (0..units.len()).map(|_| None).collect();
    // (unit, error) of every real error; the lowest unit's is reported.
    let mut errors: Vec<(usize, DenseError)> = Vec::new();
    let (p, s, f2) = (plan.clone(), stop.clone(), f.clone());
    let decode = move |u: usize, buf: &[u8], _scratch: &mut Vec<u8>| {
        let c = &p.chunks[u];
        let (off, len) = (c.value_base as usize * oe, c.num_values as usize * oe);
        // SAFETY: chunk slots are disjoint and lie inside the values buffer
        // (check_outputs: it holds value_bound elements, and the slots
        // partition [0, value_bound)), only this chunk writes its slot, and
        // every decode is joined before read_multivector returns.
        let out = unsafe { std::slice::from_raw_parts_mut((dest.values.addr + off) as *mut u8, len) };
        let threads = f2.cfg.decode_threads;
        decode_chunk(&p, c, buf, out, widen, GROUP_BYTES, threads, Some(&f2.decode), &s, &f2.stats)
    };
    run_units(&f, &plan.url, &plan.etag, &units, in_flight, &stop, landed.as_ref(), decode, |u, r| match r {
        Ok(Some(r)) => results[u] = Some(r),
        Ok(None) => {}
        Err(e) => {
            stop.store(true, Ordering::Relaxed);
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
        return Err(DenseError::Fetch(FetchError::Cancelled));
    }
    let res: Vec<ChunkResult> = results.into_iter().map(Option::unwrap).collect();
    tokio::task::spawn_blocking(move || {
        // SAFETY: every unit task has been joined, so nothing else writes
        // these buffers; their sizes were checked by check_outputs.
        let values = unsafe { std::slice::from_raw_parts_mut(dest.values.addr as *mut u8, dest.values.len as usize) };
        let offsets = unsafe { std::slice::from_raw_parts_mut(dest.offsets as *mut i64, dest.offsets_len) };
        finish(&plan, &res, offsets, values, oe)
    })
    .await
    .map_err(|e| DenseError::Corrupt(format!("finish task failed: {e}")))?
}

#[cfg(test)]
mod tests {
    use super::*;

    // ---- a tiny thrift-compact / page writer for hand-made column chunks ----

    fn uleb(mut v: u64, out: &mut Vec<u8>) {
        loop {
            let b = (v & 0x7f) as u8;
            v >>= 7;
            if v == 0 {
                out.push(b);
                return;
            }
            out.push(b | 0x80);
        }
    }

    fn zz(v: i64) -> u64 {
        ((v << 1) ^ (v >> 63)) as u64
    }

    /// One thrift-compact field: (id, value).
    enum F {
        I32(i16, i32),
        I64(i16, i64),
        Bin(i16, Vec<u8>),
        S(i16, Vec<F>),
    }

    fn enc(fields: &[F], out: &mut Vec<u8>) {
        let mut last = 0i16;
        for f in fields {
            let (id, ty) = match f {
                F::I32(i, _) => (*i, 5u8),
                F::I64(i, _) => (*i, 6),
                F::Bin(i, _) => (*i, 8),
                F::S(i, _) => (*i, 12),
            };
            out.push((((id - last) as u8) << 4) | ty);
            last = id;
            match f {
                F::I32(_, v) => uleb(zz(*v as i64), out),
                F::I64(_, v) => uleb(zz(*v), out),
                F::Bin(_, b) => {
                    uleb(b.len() as u64, out);
                    out.extend_from_slice(b);
                }
                F::S(_, s) => enc(s, out),
            }
        }
        out.push(0);
    }

    /// Levels as one bit-packed run (padded to a group of 8).
    fn packed(levels: &[u8], bw: u32) -> Vec<u8> {
        let groups = levels.len().div_ceil(8);
        let mut out = Vec::new();
        uleb(((groups as u64) << 1) | 1, &mut out);
        let mut bits = vec![0u8; groups * bw as usize];
        for (k, &l) in levels.iter().enumerate() {
            for b in 0..bw as usize {
                if (l >> b) & 1 == 1 {
                    let bit = k * bw as usize + b;
                    bits[bit / 8] |= 1 << (bit % 8);
                }
            }
        }
        out.extend(bits);
        out
    }

    const LV: MvLevels = MvLevels { d_doc: 1, d_tok: 2, max_def: 5 };

    /// A v1 PLAIN float32 data page of `(rep, def)` levels and `values`;
    /// `nulls`: the statistics' null count (None: no statistics).
    fn v1_page(reps: &[u8], defs: &[u8], values: &[f32], nulls: Option<i64>) -> Vec<u8> {
        let mut body = Vec::new();
        for (l, bw) in [(reps, 2), (defs, 3)] {
            let p = packed(l, bw);
            body.extend((p.len() as u32).to_le_bytes());
            body.extend(p);
        }
        for v in values {
            body.extend(v.to_le_bytes());
        }
        let mut dp = vec![F::I32(1, reps.len() as i32), F::I32(2, 0), F::I32(3, 3), F::I32(4, 3)];
        if let Some(z) = nulls {
            dp.push(F::S(5, vec![F::Bin(1, vec![1, 2, 3, 4]), F::Bin(2, vec![0; 4]), F::I64(3, z)]));
        }
        let mut out = Vec::new();
        enc(&[F::I32(1, 0), F::I32(2, body.len() as i32), F::I32(3, body.len() as i32), F::S(5, dp)], &mut out);
        out.extend(body);
        out
    }

    fn plan_of(chunk: &[u8], levels: u64, rows: u64) -> MultiVectorPlan {
        MultiVectorPlan {
            url: String::new(),
            etag: None,
            column: "mv".into(),
            n_rows: rows,
            value_elem: 4,
            levels: LV,
            chunks: vec![MvChunk {
                offset: 0,
                len: chunk.len() as u64,
                num_values: levels,
                row_start: 0,
                n_rows: rows,
                codec: Codec::Uncompressed,
                value_base: 0,
            }],
            value_bound: levels,
        }
    }

    fn decode(chunk: &[u8], levels: u64, rows: u64) -> DResult<(Vec<i64>, Vec<f32>, MvResult)> {
        let plan = plan_of(chunk, levels, rows);
        let mut offs = vec![0i64; rows as usize + 1];
        let mut vals = vec![0u8; levels as usize * 4];
        let r = decode_multivector(&plan, chunk, &mut offs, &mut vals, false, 2)?;
        let v = vals[..(r.n_tok * r.dim) as usize * 4]
            .chunks(4)
            .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
            .collect();
        Ok((offs, v, r))
    }

    // doc A: two tokens [1, 2], [3, 4]; doc B: one token [5, 6]
    const A_REP: [u8; 4] = [0, 2, 1, 2];
    const A_VAL: [f32; 4] = [1.0, 2.0, 3.0, 4.0];

    #[test]
    fn missing_documents_in_their_own_page() {
        let mut c = v1_page(&A_REP, &[5; 4], &A_VAL, Some(0));
        // doc B, a null doc, an empty doc
        c.extend(v1_page(&[0, 2, 0, 0], &[5, 5, 0, 1], &[5.0, 6.0], Some(2)));
        let (offs, vals, r) = decode(&c, 8, 4).unwrap();
        assert_eq!(offs, [0, 2, 3, 3, 3]);
        assert_eq!(vals, [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        assert_eq!(r, MvResult { n_tok: 3, dim: 2, null_docs: 1, empty_docs: 1 });
    }

    #[test]
    fn page_null_count_absent_or_wrong_is_refused() {
        for nulls in [None, Some(1), Some(3)] {
            let mut c = v1_page(&A_REP, &[5; 4], &A_VAL, Some(0));
            c.extend(v1_page(&[0, 2, 0, 0], &[5, 5, 0, 1], &[5.0, 6.0], nulls));
            assert!(matches!(decode(&c, 8, 4), Err(DenseError::Unsupported(_))), "{nulls:?}");
        }
        // no statistics, but nothing missing: decodes
        let mut c = v1_page(&A_REP, &[5; 4], &A_VAL, None);
        c.extend(v1_page(&[0, 2], &[5, 5], &[5.0, 6.0], None));
        assert_eq!(decode(&c, 6, 2).unwrap().0, [0, 2, 3]);
        // a null count above the page's levels
        let c = v1_page(&A_REP, &[5; 4], &A_VAL, Some(5));
        assert!(matches!(decode(&c, 4, 1), Err(DenseError::Unsupported(_))));
    }

    #[test]
    fn page_starting_mid_document_is_refused() {
        let mut c = v1_page(&[0, 2], &[5, 5], &[1.0, 2.0], Some(0));
        c.extend(v1_page(&[1, 2], &[5, 5], &[3.0, 4.0], Some(0)));
        match decode(&c, 4, 1) {
            Err(DenseError::Unsupported(m)) => assert!(m.contains("mid-document"), "{m}"),
            r => panic!("{r:?}"),
        }
        // the same in a page that also holds a missing document (general path)
        let mut c = v1_page(&[0, 2], &[5, 5], &[1.0, 2.0], Some(0));
        c.extend(v1_page(&[1, 2, 0], &[5, 5, 0], &[3.0, 4.0], Some(1)));
        assert!(matches!(decode(&c, 5, 2), Err(DenseError::Unsupported(_))));
    }

    #[test]
    fn null_or_empty_tokens_and_null_values_are_refused() {
        for d in [2u8, 3, 4] {
            let c = v1_page(&[0, 2, 1], &[5, 5, d], &[1.0, 2.0], Some(1));
            assert!(matches!(decode(&c, 3, 1), Err(DenseError::Unsupported(_))), "def {d}");
        }
    }

    #[test]
    fn bad_levels_are_corrupt() {
        // definition level above the maximum (3 bits hold up to 7)
        let c = v1_page(&[0, 2], &[5, 6], &[1.0, 2.0], Some(0));
        assert!(matches!(decode(&c, 2, 1), Err(DenseError::Corrupt(_))));
        // repetition level 3
        let c = v1_page(&[0, 3], &[5, 5], &[1.0, 2.0], Some(0));
        assert!(matches!(decode(&c, 2, 1), Err(DenseError::Corrupt(_))));
        // a missing document followed by a continuation
        let c = v1_page(&[0, 1], &[0, 5], &[1.0], Some(1));
        assert!(matches!(decode(&c, 2, 1), Err(DenseError::Corrupt(_))));
    }

    #[test]
    fn token_widths_must_agree() {
        // in one page, and across pages
        let c = v1_page(&[0, 2, 1, 2, 2], &[5; 5], &[1.0; 5], Some(0));
        assert!(matches!(decode(&c, 5, 1), Err(DenseError::Unsupported(_))));
        let mut c = v1_page(&[0, 2], &[5, 5], &[1.0; 2], Some(0));
        c.extend(v1_page(&[0, 2, 2], &[5; 3], &[1.0; 3], Some(0)));
        assert!(matches!(decode(&c, 5, 2), Err(DenseError::Unsupported(_))));
    }

    #[test]
    fn chunk_structure_errors() {
        let good = v1_page(&A_REP, &[5; 4], &A_VAL, Some(0));
        // a page running past its chunk
        assert!(matches!(decode(&good[..good.len() - 1], 4, 1), Err(DenseError::Corrupt(_))));
        // trailing data after the last level
        let mut c = good.clone();
        c.extend(v1_page(&[0, 2], &[5, 5], &[5.0, 6.0], Some(0)));
        assert!(matches!(decode(&c, 4, 1), Err(DenseError::Unsupported(_))));
        // more rows than the footer says
        assert!(matches!(decode(&c, 6, 1), Err(DenseError::Corrupt(_))));
        // an empty data page first
        let mut c = v1_page(&[], &[], &[], Some(0));
        c.extend(good.clone());
        assert!(matches!(decode(&c, 4, 1), Err(DenseError::Unsupported(_))));
        // ... but after a non-empty page it is read through
        let mut c = good.clone();
        c.extend(v1_page(&[], &[], &[], Some(0)));
        c.extend(v1_page(&[0, 2], &[5, 5], &[5.0, 6.0], Some(0)));
        assert_eq!(decode(&c, 6, 2).unwrap().0, [0, 2, 3]);
    }

    fn dict_page(values: &[f32]) -> Vec<u8> {
        let body: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        let mut out = Vec::new();
        enc(
            &[F::I32(1, 2), F::I32(2, body.len() as i32), F::I32(3, body.len() as i32),
              F::S(7, vec![F::I32(1, values.len() as i32), F::I32(2, 0)])],
            &mut out,
        );
        out.extend(body);
        out
    }

    /// A v1 RLE_DICTIONARY page whose indices are `idx` (bit width 2).
    fn dict_data_page(reps: &[u8], defs: &[u8], idx: &[u8]) -> Vec<u8> {
        let mut body = Vec::new();
        for (l, bw) in [(reps, 2), (defs, 3)] {
            let p = packed(l, bw);
            body.extend((p.len() as u32).to_le_bytes());
            body.extend(p);
        }
        body.push(2);
        body.extend(packed(idx, 2));
        let dp = vec![F::I32(1, reps.len() as i32), F::I32(2, 8), F::I32(3, 3), F::I32(4, 3),
                      F::S(5, vec![F::I64(3, 0)])];
        let mut out = Vec::new();
        enc(&[F::I32(1, 0), F::I32(2, body.len() as i32), F::I32(3, body.len() as i32), F::S(5, dp)], &mut out);
        out.extend(body);
        out
    }

    #[test]
    fn dictionary_pages() {
        let mut c = dict_page(&[7.0, 8.0, 9.0]);
        c.extend(dict_data_page(&A_REP, &[5; 4], &[2, 1, 0, 2]));
        assert_eq!(decode(&c, 4, 1).unwrap().1, [9.0, 8.0, 7.0, 9.0]);
        // an index past the dictionary
        let mut c = dict_page(&[7.0, 8.0, 9.0]);
        c.extend(dict_data_page(&A_REP, &[5; 4], &[2, 1, 3, 2]));
        assert!(matches!(decode(&c, 4, 1), Err(DenseError::Corrupt(_))));
        // two dictionary pages
        let mut c = dict_page(&[7.0]);
        c.extend(dict_page(&[7.0]));
        c.extend(dict_data_page(&A_REP, &[5; 4], &[0; 4]));
        assert!(matches!(decode(&c, 4, 1), Err(DenseError::Corrupt(_))));
        // two dictionary pages, the second between data pages
        let mut c = dict_page(&[7.0, 8.0]);
        c.extend(dict_data_page(&A_REP, &[5; 4], &[0, 1, 0, 1]));
        c.extend(dict_page(&[9.0, 9.0]));
        c.extend(dict_data_page(&[0, 2], &[5, 5], &[0, 1]));
        assert!(matches!(decode(&c, 6, 2), Err(DenseError::Corrupt(_))));
    }

    #[test]
    fn dictionary_page_after_data_is_refused() {
        // after a dictionary-encoded page: the walk would apply it to that page
        let mut c = dict_data_page(&A_REP, &[5; 4], &[0, 1, 0, 1]);
        c.extend(dict_page(&[7.0, 8.0]));
        c.extend(dict_data_page(&[0, 2], &[5, 5], &[1, 0]));
        assert!(matches!(decode(&c, 6, 2), Err(DenseError::Unsupported(_))));
        // after a PLAIN page, ahead of a dictionary-encoded one
        let mut c = v1_page(&A_REP, &[5; 4], &A_VAL, Some(0));
        c.extend(dict_page(&[7.0, 8.0]));
        c.extend(dict_data_page(&[0, 2], &[5, 5], &[1, 0]));
        assert!(matches!(decode(&c, 6, 2), Err(DenseError::Unsupported(_))));
        // after the last data page (trailing)
        let mut c = v1_page(&A_REP, &[5; 4], &A_VAL, Some(0));
        c.extend(dict_page(&[7.0, 8.0]));
        assert!(matches!(decode(&c, 4, 1), Err(DenseError::Unsupported(_))));
        // the same pages with the dictionary first decode
        let mut c = dict_page(&[7.0, 8.0]);
        c.extend(v1_page(&A_REP, &[5; 4], &A_VAL, Some(0)));
        c.extend(dict_data_page(&[0, 2], &[5, 5], &[1, 0]));
        assert_eq!(decode(&c, 6, 2).unwrap().1, [1.0, 2.0, 3.0, 4.0, 8.0, 7.0]);
    }

    #[test]
    fn statistics_null_count_parsed_beside_other_fields() {
        let page = v1_page(&A_REP, &[5; 4], &A_VAL, Some(3));
        assert_eq!(page_stat_nulls(&page).unwrap(), Some(3));
        let page = v1_page(&A_REP, &[5; 4], &A_VAL, None);
        assert_eq!(page_stat_nulls(&page).unwrap(), None);
    }

    #[test]
    fn page_groups_split_one_chunk() {
        // many pages over several groups, decoded on several threads with
        // and without permits, give the same result
        let mut c = Vec::new();
        let mut want = vec![0i64];
        let mut vals = Vec::new();
        for d in 0..200u32 {
            let toks = 1 + d % 3;
            let mut reps = Vec::new();
            for t in 0..toks {
                reps.extend([if t == 0 { 0 } else { 1 }, 2]);
            }
            let v: Vec<f32> = (0..2 * toks).map(|i| (d * 10 + i) as f32).collect();
            c.extend(v1_page(&reps, &vec![5; reps.len()], &v, Some(0)));
            want.push(want.last().unwrap() + toks as i64);
            vals.extend(v);
        }
        let levels = vals.len() as u64;
        let plan = plan_of(&c, levels, 200);
        let sem = Semaphore::new(3);
        for (threads, group) in [(1, 1), (2, 1), (8, 1), (8, 100), (8, 1 << 20)] {
            for permits in [None, Some(&sem)] {
                let mut out = vec![0u8; levels as usize * 4];
                let stop = AtomicBool::new(false);
                let st = DecodeStats::default();
                let r = decode_chunk(&plan, &plan.chunks[0], &c, &mut out, false, group, threads, permits, &stop, &st)
                    .unwrap();
                if group == 1 && threads > 1 {
                    assert!(st.peak_page_decodes.load(Ordering::Relaxed) >= 1);
                }
                let mut offs = vec![0i64; 201];
                let res = finish(&plan, &[r], &mut offs, &mut out, 4).unwrap();
                assert_eq!(offs, want);
                assert_eq!(res.dim, 2);
                let got: Vec<f32> = out.chunks(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect();
                assert_eq!(got, vals);
            }
        }
        assert_eq!(sem.available_permits(), 3);
    }

    #[test]
    fn f16_widening_is_exact() {
        for h in 0..=u16::MAX {
            let s = if h & 0x8000 != 0 { -1.0f64 } else { 1.0 };
            let e = ((h >> 10) & 0x1f) as i32;
            let m = (h & 0x3ff) as f64;
            let got = f32::from_bits(f16_to_f32_bits(h));
            if e == 0x1f {
                if m == 0.0 {
                    assert_eq!(got, (s * f64::INFINITY) as f32);
                } else {
                    assert!(got.is_nan());
                }
                continue;
            }
            let want = if e == 0 { s * m * 2f64.powi(-24) } else { s * (1.0 + m / 1024.0) * 2f64.powi(e - 15) };
            assert_eq!(got.to_bits(), (want as f32).to_bits(), "{h:#06x}");
        }
    }
}
