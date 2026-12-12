//! Fast path for decoding a Parquet dense-vector column directly into a
//! row-major `[n_rows, dim]` buffer without Arrow intermediates or the GIL.
//!
//! Guarantees bitwise equivalence with PyArrow's `dense_to_2d` output.
//! Unsupported layouts fall back to PyArrow.
//!
//! Supports fixed-width, non-null float32/float16 lists; Parquet v1/v2
//! data pages; plain/dictionary encoding; and uncompressed, Snappy,
//! Gzip, Zstd, and LZ4_RAW compression.

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;

use parquet::basic::{
    Compression, ConvertedType, LogicalType, Repetition, Type as PhysicalType,
};
use parquet::file::metadata::ParquetMetaDataReader;
use tokio::task::JoinSet;

use crate::core::{DecodeStats, Dest, FetchError, Fetcher, ReadOpts, Span};

#[derive(Debug, thiserror::Error)]
pub enum DenseError {
    /// The file is fine, but not something this fast path decodes exactly:
    /// fall back to pyarrow.
    #[error("unsupported layout: {0}")]
    Unsupported(String),
    /// The bytes contradict themselves (bad thrift, sizes that don't add up).
    #[error("corrupt parquet: {0}")]
    Corrupt(String),
    /// The file decodes, but its data is refused (e.g. a sparse row whose
    /// indices and values lists differ in length) or the caller's buffers
    /// do not fit it: pyarrow-based readers raise ValueError here too.
    #[error("{0}")]
    Invalid(String),
    /// The read asked for the finite check and a decoded value is NaN or
    /// inf. Raised only once every chunk has decoded, so the destination
    /// holds the whole file.
    #[error("{0}")]
    NonFinite(String),
    #[error(transparent)]
    Fetch(#[from] FetchError),
}

pub type DResult<T> = std::result::Result<T, DenseError>;

fn unsupported<T>(msg: impl Into<String>) -> DResult<T> {
    Err(DenseError::Unsupported(msg.into()))
}

fn corrupt<T>(msg: impl Into<String>) -> DResult<T> {
    Err(DenseError::Corrupt(msg.into()))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Codec {
    Uncompressed,
    Snappy,
    Gzip,
    Zstd,
    Lz4Raw,
}

impl Codec {
    pub(crate) fn from_parquet(c: Compression) -> DResult<Self> {
        Ok(match c {
            Compression::UNCOMPRESSED => Codec::Uncompressed,
            Compression::SNAPPY => Codec::Snappy,
            Compression::GZIP(_) => Codec::Gzip,
            Compression::ZSTD(_) => Codec::Zstd,
            Compression::LZ4_RAW => Codec::Lz4Raw,
            other => return unsupported(format!("codec {other:?}")),
        })
    }

    pub fn name(&self) -> &'static str {
        match self {
            Codec::Uncompressed => "uncompressed",
            Codec::Snappy => "snappy",
            Codec::Gzip => "gzip",
            Codec::Zstd => "zstd",
            Codec::Lz4Raw => "lz4_raw",
        }
    }

    /// Check a page's claimed decompressed size against what `src` can
    /// expand to, before anything is allocated or written (block codecs and
    /// uncompressed pages only; the stream codecs check while decoding).
    fn check_claim(&self, src: &[u8], expected: usize) -> DResult<()> {
        match self {
            Codec::Snappy => {
                let n = snap::raw::decompress_len(src).map_err(|e| DenseError::Corrupt(format!("snappy: {e}")))?;
                // A snappy element expands at most ~21x; the preamble
                // must agree with the header and with that bound.
                if n != expected || n > src.len().saturating_mul(22).saturating_add(64) {
                    return corrupt(format!("snappy page of {n} bytes, header says {expected}"));
                }
            }
            Codec::Lz4Raw => {
                if expected > src.len().saturating_mul(255).saturating_add(64) {
                    return corrupt("lz4_raw page claims more than the format can expand to");
                }
            }
            Codec::Uncompressed => {
                // The bytes ARE the page -- check before allocating, never
                // trust the claimed size.
                if src.len() != expected {
                    return corrupt(format!("uncompressed page holds {} bytes, header says {expected}", src.len()));
                }
            }
            Codec::Gzip | Codec::Zstd => {}
        }
        Ok(())
    }

    /// Whether `decompress_into` applies: a block codec that writes its
    /// output straight into a fixed-size slice.
    pub(crate) fn writes_in_place(&self) -> bool {
        matches!(self, Codec::Snappy | Codec::Lz4Raw)
    }

    /// `decompress_vec` into a slice of exactly the page's decompressed size
    /// (Snappy / LZ4_RAW only, see `writes_in_place`): the same checks and
    /// errors, without a scratch buffer in between.
    pub(crate) fn decompress_into(&self, src: &[u8], out: &mut [u8]) -> DResult<()> {
        debug_assert!(self.writes_in_place());
        self.check_claim(src, out.len())?;
        self.decompress(src, out)
    }

    /// Decompresses `src` into `out`, validating the expected output size
    /// and bounding allocations to prevent malformed-header overflows.
    pub(crate) fn decompress_vec(&self, src: &[u8], expected: usize, out: &mut Vec<u8>) -> DResult<()> {
        use std::io::Read;
        match self {
            Codec::Uncompressed | Codec::Snappy | Codec::Lz4Raw => {
                self.check_claim(src, expected)?;
                sized(out, expected)?;
                self.decompress(src, &mut out[..])
            }
            Codec::Gzip | Codec::Zstd => {
                out.clear();
                let limit = expected as u64 + 1;
                if *self == Codec::Gzip {
                    // Arrow writes gzip framing but accepts zlib framing too.
                    let is_gzip = src.starts_with(&[0x1f, 0x8b]);
                    let mut zl = flate2::bufread::ZlibDecoder::new(src);
                    let mut gz = flate2::bufread::MultiGzDecoder::new(src);
                    let d: &mut dyn Read = if is_gzip { &mut gz } else { &mut zl };
                    d.take(limit)
                        .read_to_end(out)
                        .map_err(|e| DenseError::Corrupt(format!("gzip: {e}")))?;
                    let rest = if is_gzip { gz.into_inner() } else { zl.into_inner() };
                    if !rest.is_empty() {
                        return corrupt(format!("{} bytes after the compressed stream", rest.len()));
                    }
                } else {
                    let mut d = zstd::stream::read::Decoder::with_buffer(src)
                        .map_err(|e| DenseError::Corrupt(format!("zstd: {e}")))?;
                    (&mut d)
                        .take(limit)
                        .read_to_end(out)
                        .map_err(|e| DenseError::Corrupt(format!("zstd: {e}")))?;
                }
                if out.len() != expected {
                    return corrupt(format!(
                        "{} page decompressed to {} bytes, header says {expected}",
                        self.name(),
                        out.len()
                    ));
                }
                Ok(())
            }
        }
    }

    /// Decompress `src` into exactly `out.len()` bytes.
    fn decompress(&self, src: &[u8], out: &mut [u8]) -> DResult<()> {
        let n = match self {
            Codec::Uncompressed => {
                if src.len() != out.len() {
                    return corrupt(format!(
                        "uncompressed page holds {} bytes, header says {}",
                        src.len(),
                        out.len()
                    ));
                }
                out.copy_from_slice(src);
                out.len()
            }
            Codec::Snappy => snap::raw::Decoder::new()
                .decompress(src, out)
                .map_err(|e| DenseError::Corrupt(format!("snappy: {e}")))?,
            Codec::Gzip => {
                use std::io::Read;
                // Arrow writes gzip framing but accepts zlib framing too.
                let is_gzip = src.starts_with(&[0x1f, 0x8b]);
                let mut zl = flate2::bufread::ZlibDecoder::new(src);
                let mut gz = flate2::bufread::MultiGzDecoder::new(src);
                let d: &mut dyn Read = if is_gzip { &mut gz } else { &mut zl };
                let mut filled = 0;
                while filled < out.len() {
                    let k = d
                        .read(&mut out[filled..])
                        .map_err(|e| DenseError::Corrupt(format!("gzip: {e}")))?;
                    if k == 0 {
                        break;
                    }
                    filled += k;
                }
                // Anything left over means the header's size was wrong.
                let mut extra = [0u8; 1];
                if filled == out.len()
                    && d.read(&mut extra).map_err(|e| DenseError::Corrupt(format!("gzip: {e}")))? != 0
                {
                    return corrupt("gzip page decompresses past its declared size");
                }
                // ... and so do input bytes after the stream (pyarrow refuses them).
                let rest = if is_gzip { gz.into_inner() } else { zl.into_inner() };
                if !rest.is_empty() {
                    return corrupt(format!("{} bytes after the compressed stream", rest.len()));
                }
                filled
            }
            Codec::Zstd => zstd::bulk::Decompressor::new()
                .and_then(|mut d| d.decompress_to_buffer(src, out))
                .map_err(|e| DenseError::Corrupt(format!("zstd: {e}")))?,
            Codec::Lz4Raw => {
                lz4_block_rules(src, out.len())?;
                lz4_flex::block::decompress_into(src, out)
                    .map_err(|e| DenseError::Corrupt(format!("lz4_raw: {e}")))?
            }
        };
        if n != out.len() {
            return corrupt(format!(
                "{} page decompressed to {n} bytes, header says {}",
                self.name(),
                out.len()
            ));
        }
        Ok(())
    }
}

/// Validates LZ4 block termination rules required by PyArrow without
/// decompressing, ensuring compatible decoding behavior.
fn lz4_block_rules(src: &[u8], out_len: usize) -> DResult<()> {
    let bad = |m: &str| DenseError::Corrupt(format!("lz4_raw: {m}"));
    let mut i = 0usize;
    let mut o = 0usize; // output position
    let read_len = |i: &mut usize, mut n: usize| -> DResult<usize> {
        if n == 15 {
            loop {
                let b = *src.get(*i).ok_or_else(|| bad("truncated length"))?;
                *i += 1;
                n = n.checked_add(b as usize).ok_or_else(|| bad("length overflow"))?;
                if b != 255 {
                    break;
                }
            }
        }
        Ok(n)
    };
    while i < src.len() {
        let token = src[i];
        i += 1;
        let lit = read_len(&mut i, (token >> 4) as usize)?;
        i = i.checked_add(lit).filter(|&e| e <= src.len()).ok_or_else(|| bad("literals past input"))?;
        o = o.checked_add(lit).ok_or_else(|| bad("output overflow"))?;
        if i == src.len() {
            break; // last sequence: literals only
        }
        if i + 2 > src.len() {
            return Err(bad("truncated match offset"));
        }
        i += 2;
        let mlen = read_len(&mut i, (token & 15) as usize)?.checked_add(4).ok_or_else(|| bad("length overflow"))?;
        if o + 12 > out_len || o + mlen + 5 > out_len {
            return Err(bad("match too close to the end of the block"));
        }
        o += mlen;
    }
    Ok(())
}

/// One row group's column chunk.
#[derive(Debug, Clone)]
pub struct ChunkPlan {
    /// File byte range of the whole chunk (dictionary page included).
    pub offset: u64,
    pub len: u64,
    /// First row of this row group in the file, and its row count.
    pub row_start: u64,
    pub n_rows: u64,
    /// Number of LEVELS (== values, once nulls are ruled out) in the chunk.
    pub num_values: u64,
    pub codec: Codec,
}

/// Everything needed to decode one file's dense column. Built from the footer
/// alone (`plan_dense`), so the caller can size its destination first.
#[derive(Debug, Clone)]
pub struct DensePlan {
    pub url: String,
    pub column: String,
    pub n_rows: u64,
    pub dim: u64,
    /// Bytes per element: 4 (float32) or 2 (float16).
    pub elem: usize,
    pub max_def: i16,
    pub codec: Codec,
    pub chunks: Vec<ChunkPlan>,
    /// ETag of the object version the footer was read from; every chunk read
    /// must match it, so a file rewritten mid-read is never stitched together.
    pub etag: Option<String>,
}

impl DensePlan {
    pub fn dtype(&self) -> &'static str {
        if self.elem == 2 { "float16" } else { "float32" }
    }

    /// Size of the decoded `[n_rows, dim]` output in bytes.
    pub fn nbytes(&self) -> u64 {
        self.n_rows * self.dim * self.elem as u64
    }

    /// Bytes fetched from storage (the column's chunks only).
    pub fn column_bytes(&self) -> u64 {
        self.chunks.iter().map(|c| c.len).sum()
    }
}

// ---------------------------------------------------------------------------
// Footer -> plan
// ---------------------------------------------------------------------------

/// How much of the file tail to fetch speculatively; one GET covers the
/// footer of any file we care about (Pes2o: ~10 KB).
const TAIL_GUESS: u64 = 256 << 10;

async fn fetch_vec(f: &Fetcher, url: &str, offset: u64, len: u64, opts: &ReadOpts) -> DResult<Vec<u8>> {
    let mut v = vec![0u8; len as usize];
    if len > 0 {
        let dest = Dest { addr: v.as_mut_ptr() as usize, len };
        f.read_spans_opts(url, &[Span { src: offset, len, dst: 0 }], dest, opts.clone()).await?;
    }
    Ok(v)
}

/// HEAD `url` and fetch its raw thrift footer (without length and magic).
/// Returns `(footer, file size, ETag)`; the ETag pins every later read of
/// this plan to the object version the footer came from, and a
/// caller-supplied `size` must agree with the HEAD.
pub(crate) async fn fetch_footer(
    f: &Fetcher,
    url: &str,
    size: Option<u64>,
    stop: Arc<AtomicBool>,
) -> DResult<(Vec<u8>, u64, Option<String>)> {
    // Raced with `stop` (dropping a HEAD future is always safe).
    let (head_size, etag) = tokio::select! {
        r = f.head(url) => r?,
        _ = crate::core::stopped(&stop) => return Err(DenseError::Fetch(FetchError::Cancelled)),
    };
    if let Some(s) = size {
        if s != head_size {
            return Err(DenseError::Fetch(FetchError::Changed(format!(
                "{url}: expected {s} bytes, object has {head_size}"
            ))));
        }
    }
    let size = head_size;
    let opts = ReadOpts { stop, if_match: etag.clone() };
    if size < 12 {
        return corrupt(format!("{url}: {size} bytes is too small for a parquet file"));
    }
    let tail_len = TAIL_GUESS.min(size);
    let tail = fetch_vec(f, url, size - tail_len, tail_len, &opts).await?;
    let magic = &tail[tail.len() - 4..];
    if magic == b"PARE" {
        return unsupported("encrypted footer");
    }
    if magic != b"PAR1" {
        return corrupt(format!("{url}: missing PAR1 footer magic"));
    }
    let flen = u32::from_le_bytes(tail[tail.len() - 8..tail.len() - 4].try_into().unwrap()) as u64;
    if flen + 8 > size {
        return corrupt(format!("{url}: footer length {flen} exceeds file size {size}"));
    }
    let footer = if flen + 8 <= tail_len {
        tail[(tail_len - 8 - flen) as usize..(tail_len - 8) as usize].to_vec()
    } else {
        fetch_vec(f, url, size - 8 - flen, flen, &opts).await?
    };
    Ok((footer, size, etag))
}

/// Read the footer of `url` and plan decoding of top-level column `column`.
pub async fn plan_dense(f: &Fetcher, url: &str, column: &str, size: Option<u64>, stop: Arc<AtomicBool>) -> DResult<DensePlan> {
    // Always HEAD: the ETag pins every later read to this object version
    // (and a caller-supplied size must agree with it).
    let (footer, size, etag) = fetch_footer(f, url, size, stop).await?;
    let mut plan = plan_from_footer(&footer, column, size)?;
    plan.url = url.to_string();
    plan.etag = etag;
    Ok(plan)
}

/// Extract column chunk offsets and sizes from a raw Parquet footer without I/O.
/// Returns (data_page_offset, dictionary_page_offset, total_compressed_size)
/// for each requested leaf in each row group, ordered by row group.
/// Validates the footer before pyarrow access, avoiding crashes on malformed metadata.
pub fn chunk_spans(footer: &[u8], leaves: &[usize]) -> DResult<Vec<(i64, Option<i64>, i64)>> {
    check_footer_thrift(footer)?;
    let md = ParquetMetaDataReader::decode_metadata(footer)
        .map_err(|e| DenseError::Corrupt(format!("footer: {e}")))?;
    let schema = md.file_metadata().schema_descr();
    let ncols = schema.num_columns();
    if let Some(&bad) = leaves.iter().find(|&&l| l >= ncols) {
        return unsupported(format!("leaf {bad} out of range ({ncols} columns)"));
    }
    let mut out = Vec::with_capacity(md.num_row_groups() * leaves.len());
    for rg in md.row_groups() {
        if rg.num_columns() != ncols {
            return unsupported("row group column count differs from the schema");
        }
        // A row group claiming more rows than a chunk holds values makes
        // pyarrow size its reads from the bogus count (the fetch fuzz saw a
        // 2^32-row claim balloon a BufferReader decode to 7.6 GB); the dense
        // planner refuses it for the same reason.
        if rg.num_rows() < 0 {
            return corrupt("negative row count in footer");
        }
        // pyarrow validates every chunk's size statistics when it builds
        // ColumnChunkMetaData; mirror plan_from_footer's checks.
        for (j, cc) in rg.columns().iter().enumerate() {
            let d = schema.column(j);
            if cc.num_values() < rg.num_rows() {
                return unsupported(format!(
                    "column chunk with {} values in a row group of {} rows",
                    cc.num_values(),
                    rg.num_rows()
                ));
            }
            if cc.unencoded_byte_array_data_bytes().is_some() && d.physical_type() != PhysicalType::BYTE_ARRAY {
                return unsupported("unencoded_byte_array_data_bytes on a non-BYTE_ARRAY column");
            }
            for (h, max, what) in [
                (cc.definition_level_histogram(), d.max_def_level(), "definition"),
                (cc.repetition_level_histogram(), d.max_rep_level(), "repetition"),
            ] {
                if let Some(h) = h {
                    if h.len() != 0 && h.len() != max as usize + 1 {
                        return unsupported(format!("{what} level histogram of {} for max level {max}", h.len()));
                    }
                }
            }
        }
        for &l in leaves {
            let cc = rg.column(l);
            out.push((cc.data_page_offset(), cc.dictionary_page_offset(), cc.compressed_size()));
        }
    }
    Ok(out)
}

pub fn plan_from_footer(footer: &[u8], column: &str, file_size: u64) -> DResult<DensePlan> {
    check_footer_thrift(footer)?;
    let md = ParquetMetaDataReader::decode_metadata(footer)
        .map_err(|e| DenseError::Corrupt(format!("footer: {e}")))?;
    let schema = md.file_metadata().schema_descr();

    // Accept only Parquet schemas PyArrow interprets as flat primitive lists;
    // reject nested, ambiguous, or incompatible layouts.
    let root = schema.root_schema();
    // pyarrow's dataset read (what nova-bf's pyarrow path uses) refuses a
    // file with ANY duplicated top-level name, not just the requested one.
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
    let not_list = || unsupported::<()>(format!("column {column:?} is not a flat list of floats"));
    let rep_of = |t: &parquet::schema::types::Type| {
        let i = t.get_basic_info();
        if i.has_repetition() { Some(i.repetition()) } else { None }
    };
    let annotated = |t: &parquet::schema::types::Type| {
        let i = t.get_basic_info();
        i.logical_type_ref().is_some() || i.converted_type() != ConvertedType::NONE
    };
    if top.is_primitive() {
        if rep_of(top) != Some(Repetition::REPEATED) {
            not_list()?;
        }
    } else {
        let info = top.get_basic_info();
        // Ensure the column is a list with exactly one child and no conflicting type metadata.
        let logical_ok = matches!(info.logical_type_ref(), None | Some(LogicalType::List));
        let converted_ok = matches!(info.converted_type(), ConvertedType::NONE | ConvertedType::LIST);
        let is_list_annot = logical_ok
            && converted_ok
            && (matches!(info.logical_type_ref(), Some(LogicalType::List))
                || info.converted_type() == ConvertedType::LIST);
        if !is_list_annot || rep_of(top) == Some(Repetition::REPEATED) || top.get_fields().len() != 1 {
            not_list()?;
        }
        let r = &top.get_fields()[0];
        if rep_of(r) != Some(Repetition::REPEATED) {
            not_list()?;
        }
        if r.is_group() {
            if annotated(r)
                || r.name() == "array"
                || r.name() == format!("{column}_tuple")
                || r.get_fields().len() != 1
            {
                not_list()?;
            }
            let e = &r.get_fields()[0];
            if !e.is_primitive() || rep_of(e) == Some(Repetition::REPEATED) {
                not_list()?;
            }
        }
    }

    let leaves: Vec<usize> = (0..schema.num_columns())
        .filter(|&i| schema.column(i).path().parts().first().map(|s| s.as_str()) == Some(column))
        .collect();
    if leaves.len() != 1 {
        return unsupported(format!("column {column:?} has {} leaves, expected 1", leaves.len()));
    }
    let ci = leaves[0];
    let cd = schema.column(ci);
    if cd.max_rep_level() != 1 {
        return unsupported(format!("max repetition level {} (nested lists?)", cd.max_rep_level()));
    }
    let elem = match cd.physical_type() {
        PhysicalType::FLOAT if cd.logical_type_ref().is_none() => 4usize,
        PhysicalType::FIXED_LEN_BYTE_ARRAY
            if cd.type_length() == 2 && matches!(cd.logical_type_ref(), Some(LogicalType::Float16)) =>
        {
            2usize
        }
        other => {
            return unsupported(format!(
                "element type {other:?} (logical {:?}); only float32 / float16",
                cd.logical_type_ref()
            ))
        }
    };

    let ovf = || DenseError::Corrupt("row/value counts in the footer overflow".into());
    let mut chunks = Vec::with_capacity(md.num_row_groups());
    let mut codec: Option<Codec> = None;
    let mut row_start = 0u64;
    let mut total_values = 0u64;
    for rg in md.row_groups() {
        // pyarrow validates every column's size-statistics level histograms
        // (length must be max level + 1) and refuses the file otherwise;
        // parquet-rs does not -- refuse too.
        for (j, other) in rg.columns().iter().enumerate() {
            let d = schema.column(j);
            // Every column chunk holds at least one level per row. When any
            // chunk (even an unread one) claims fewer, pyarrow silently reads
            // only that many rows of the whole row group -- refuse.
            if other.num_values() < rg.num_rows() {
                return unsupported(format!(
                    "column chunk with {} values in a row group of {} rows",
                    other.num_values(),
                    rg.num_rows()
                ));
            }
            // pyarrow's SizeStatistics::Validate also refuses this field on
            // any non-BYTE_ARRAY column.
            if other.unencoded_byte_array_data_bytes().is_some()
                && d.physical_type() != PhysicalType::BYTE_ARRAY
            {
                return unsupported("unencoded_byte_array_data_bytes on a non-BYTE_ARRAY column");
            }
            for (h, max, what) in [
                (other.definition_level_histogram(), d.max_def_level(), "definition"),
                (other.repetition_level_histogram(), d.max_rep_level(), "repetition"),
            ] {
                if let Some(h) = h {
                    if h.len() != 0 && h.len() != max as usize + 1 {
                        return unsupported(format!("{what} level histogram of {} for max level {max}", h.len()));
                    }
                }
            }
        }
        let cc = rg.column(ci);
        if rg.num_rows() < 0 || cc.num_values() < 0 || cc.compressed_size() < 0 {
            return corrupt("negative count in footer");
        }
        // pyarrow builds the codec and the chunk range for EVERY row group,
        // empty ones included, so validate both before skipping anything.
        let c = Codec::from_parquet(cc.compression())?;
        {
            // The chunk starts at its dictionary page if any (as in the
            // range check below), else at its first data page.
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
        }
        if rg.num_rows() == 0 {
            // Nothing to decode (pyarrow writes an empty table as one
            // zero-row group whose chunk offset is 0). Values without rows
            // would be a contradiction.
            if cc.num_values() != 0 {
                return corrupt("row group with 0 rows holds values");
            }
            continue;
        }
        codec.get_or_insert(c);
        let start = match cc.dictionary_page_offset() {
            // Some old writers record 0 for "no dictionary"; a real
            // dictionary page always precedes the first data page.
            Some(d) if d > 0 && d < cc.data_page_offset() => d,
            _ => cc.data_page_offset(),
        };
        if start < 4 {
            return corrupt(format!("column chunk starts at offset {start}"));
        }
        let (offset, len) = (start as u64, cc.compressed_size() as u64);
        if offset.checked_add(len).map_or(true, |end| end > file_size) {
            return corrupt(format!("column chunk [{offset}, +{len}) runs past the file ({file_size} bytes)"));
        }
        let n_rows = rg.num_rows() as u64;
        chunks.push(ChunkPlan { offset, len, row_start, n_rows, num_values: cc.num_values() as u64, codec: c });
        row_start = row_start.checked_add(n_rows).ok_or_else(ovf)?;
        total_values = total_values.checked_add(cc.num_values() as u64).ok_or_else(ovf)?;
    }
    let n_rows = row_start;
    let dim = if n_rows == 0 {
        0
    } else {
        if total_values % n_rows != 0 {
            return unsupported(format!("{total_values} values over {n_rows} rows: rows are ragged"));
        }
        total_values / n_rows
    };
    if n_rows > 0 && dim == 0 {
        return unsupported("zero-width vectors");
    }
    // Every byte offset used later (nbytes, row_start * row_bytes) is at most
    // this product, so checking it once here makes all of them overflow-free
    // -- and keeps every slice length within isize::MAX.
    let nbytes = n_rows
        .checked_mul(dim)
        .and_then(|v| v.checked_mul(elem as u64))
        .filter(|&b| b <= isize::MAX as u64)
        .ok_or_else(ovf)?;
    let _ = nbytes;
    for c in &chunks {
        if Some(c.num_values) != c.n_rows.checked_mul(dim) {
            return unsupported(format!(
                "row group with {} rows holds {} values, expected {} rows x dim {dim}",
                c.n_rows, c.num_values, c.n_rows
            ));
        }
    }
    Ok(DensePlan {
        url: String::new(),
        column: column.to_string(),
        n_rows,
        dim,
        elem,
        max_def: cd.max_def_level(),
        codec: codec.unwrap_or(Codec::Uncompressed),
        chunks,
        etag: None,
    })
}

// Minimal Thrift compact decoder for Parquet page headers.
// Reject duplicate field IDs to ensure consistent behavior with PyArrow.
#[derive(Default)]
struct FieldSet {
    ids: Vec<i16>,
}

impl FieldSet {
    fn insert(&mut self, id: i16) -> DResult<()> {
        if self.ids.contains(&id) {
            return unsupported(format!("thrift field {id} repeated in one struct"));
        }
        self.ids.push(id);
        Ok(())
    }
}

/// Size limits on thrift containers / binaries (pyarrow refuses larger ones
/// in page headers; nothing legitimate in a dense column comes close).
const MAX_THRIFT_BINARY: u64 = 16 << 20;
const MAX_THRIFT_CONTAINER: u64 = 1_000_000; // pyarrow's thrift container limit
/// pyarrow's kDefaultMaxPageHeaderSize.
const MAX_PAGE_HEADER: usize = 16 << 20;
/// pyarrow's thrift string limit for the footer.
const MAX_FOOTER_BINARY: u64 = 100_000_000;

/// Expected Thrift wire types for Parquet footer fields, indexed by
/// nested field-ID paths. List elements share their parent path.
fn expected_type(path: &[i16], id: i16) -> Option<u8> {
    let (i32_, i64_, bin, list, st) = (5u8, 6u8, 8u8, 9u8, 12u8);
    match (path, id) {
        ([], 1) => Some(i32_),
        ([], 2) | ([], 4) | ([], 5) | ([], 7) => Some(list),
        ([], 3) => Some(i64_),
        ([], 6) => Some(bin),
        ([2], 1 | 2 | 3 | 5 | 6 | 7 | 8 | 9) => Some(i32_),
        ([2], 4) => Some(bin),
        ([2], 10) => Some(st),
        ([2, 10], _) => Some(st), // LogicalType union members are all structs
        ([4], 1 | 4) => Some(list),
        ([4], 2 | 3 | 5 | 6) => Some(i64_),
        ([4], 7) => Some(4), // i16
        ([4, 1], 1) => Some(bin),
        ([4, 1], 2 | 4 | 6) => Some(i64_),
        ([4, 1], 3) => Some(st),
        ([4, 1], 5 | 7) => Some(i32_),
        ([4, 1, 3], 1 | 4 | 15) => Some(i32_),
        ([4, 1, 3], 2 | 3 | 8 | 13) => Some(list),
        ([4, 1, 3], 5 | 6 | 7 | 9 | 10 | 11 | 14) => Some(i64_),
        ([4, 1, 3], 12 | 16) => Some(st),
        _ => None,
    }
}

/// Validates Parquet footer metadata, rejecting duplicate field IDs
/// and encrypted columns to ensure PyArrow-compatible behavior.
fn check_footer_thrift(footer: &[u8]) -> DResult<()> {
    /// num_children of each SchemaElement, in order (None = leaf/absent).
    struct W {
        children: Vec<Option<i64>>,
        /// SchemaElement.type (physical type) per schema element, in order.
        types: Vec<Option<i64>>,
        /// ColumnMetaData.type of every column chunk, in footer order.
        chunk_types: Vec<Option<i64>>,
        /// Byte lengths of each chunk's Statistics min/max values (fields
        /// max=1, min=2, max_value=5, min_value=6), aligned with chunk_types.
        stat_lens: Vec<Vec<u64>>,
    }
    /// i16/i32 varints: pyarrow's thrift truncates the raw varint to 32 bits
    /// BEFORE zigzag, parquet-rs zigzags 64 bits then truncates -- they
    /// disagree whenever the raw varint is >= 2^32. Refuse those.
    fn small_int(t: &mut Thrift) -> DResult<i64> {
        let raw = t.uvarint()?;
        if raw >> 32 != 0 {
            return unsupported("footer i16/i32 varint wider than 32 bits");
        }
        let raw = raw as u32;
        Ok(((raw >> 1) as i32 ^ -((raw & 1) as i32)) as i64)
    }
    fn walk_struct(t: &mut Thrift, w: &mut W, depth: u32, path: &mut Vec<i16>) -> DResult<()> {
        if depth > 64 {
            return corrupt("footer nested too deeply");
        }
        if path.as_slice() == [2] {
            if w.children.len() >= 100_000 {
                return unsupported("schema with more than 100000 elements");
            }
            w.children.push(None);
            w.types.push(None);
        }
        if path.as_slice() == [4, 1, 3] {
            w.chunk_types.push(None);
            w.stat_lens.push(Vec::new());
        }
        let mut last = 0i16;
        let mut seen = FieldSet::default();
        while let Some((id, ty)) = t.field(&mut last)? {
            seen.insert(id)?;
            // A known field carrying the wrong wire type is SKIPPED by
            // pyarrow's reader (treated as absent) but may be coerced by
            // parquet-rs: the two would see different metadata.
            if let Some(want) = expected_type(path, id) {
                let ok = if want == 1 { ty == 1 || ty == 2 } else { ty == want };
                if !ok {
                    return unsupported(format!("footer field {path:?}/{id} has thrift type {ty}, expected {want}"));
                }
            }
            if path.as_slice() == [2] && id == 5 && ty == 5 {
                let n = small_int(t)?;
                *w.children.last_mut().unwrap() = Some(n);
                continue;
            }
            if path.as_slice() == [2] && id == 1 && ty == 5 {
                let v = small_int(t)?;
                *w.types.last_mut().unwrap() = Some(v);
                continue;
            }
            if path.as_slice() == [4, 1, 3] && id == 1 && ty == 5 {
                let v = small_int(t)?;
                *w.chunk_types.last_mut().unwrap() = Some(v);
                continue;
            }
            // ColumnMetaData.statistics(12) min/max values: pyarrow decodes
            // them on read and refuses a wrong-sized fixed-width value.
            if path.as_slice() == [4, 1, 3, 12] && matches!(id, 1 | 2 | 5 | 6) && ty == 8 {
                let n = t.uvarint()?;
                if n > MAX_FOOTER_BINARY {
                    return unsupported(format!("footer binary of {n} bytes"));
                }
                t.skip_bytes(n)?;
                if let Some(v) = w.stat_lens.last_mut() {
                    v.push(n);
                }
                continue;
            }
            path.push(id);
            // FileMetaData.row_groups(4) > RowGroup.columns(1) > ColumnChunk.{8,9}
            if path.len() == 3 && path[0] == 4 && path[1] == 1 && (id == 8 || id == 9) {
                return unsupported("encrypted column chunk");
            }
            walk_value(t, w, ty, depth, path)?;
            path.pop();
        }
        Ok(())
    }
    fn walk_value(t: &mut Thrift, w: &mut W, ty: u8, depth: u32, path: &mut Vec<i16>) -> DResult<()> {
        match ty {
            12 => walk_struct(t, w, depth + 1, path),
            4 | 5 => small_int(t).map(|_| ()),
            9 | 10 => {
                let h = t.byte()?;
                let n = if h >> 4 == 15 { t.uvarint()? } else { (h >> 4) as u64 };
                if n > MAX_THRIFT_CONTAINER {
                    return unsupported(format!("footer list of {n} elements"));
                }
                let et = h & 0x0f;
                for _ in 0..n {
                    if et == 1 || et == 2 {
                        t.skip_bytes(1)?;
                    } else {
                        walk_value(t, w, et, depth + 1, path)?;
                    }
                }
                Ok(())
            }
            8 => {
                let n = t.uvarint()?;
                if n > MAX_FOOTER_BINARY {
                    return unsupported(format!("footer binary of {n} bytes"));
                }
                t.skip_bytes(n)
            }
            11 => {
                let n = t.uvarint()?;
                if n > MAX_THRIFT_CONTAINER {
                    return unsupported(format!("footer map of {n} entries"));
                }
                if n == 0 {
                    return Ok(());
                }
                let kv = t.byte()?;
                for _ in 0..n {
                    for et in [kv >> 4, kv & 0x0f] {
                        if et == 1 || et == 2 {
                            t.skip_bytes(1)?;
                        } else {
                            walk_value(t, w, et, depth + 1, path)?;
                        }
                    }
                }
                Ok(())
            }
            _ => t.skip(ty, depth.min(31)),
        }
    }
    let mut t = Thrift { b: footer, pos: 0 };
    let mut w = W { children: Vec::new(), types: Vec::new(), chunk_types: Vec::new(), stat_lens: Vec::new() };
    walk_struct(&mut t, &mut w, 0, &mut Vec::new())?;
    // pyarrow decodes column statistics when it reads a file and refuses one
    // whose fixed-width min/max has the wrong size ("Unexpected end of
    // stream"); the decoder never looks at them, so refuse too (any column).
    for (ct, lens) in w.chunk_types.iter().zip(&w.stat_lens) {
        let width = match ct {
            Some(0) => Some(1), // BOOLEAN (one PLAIN byte)
            Some(1) | Some(4) => Some(4), // INT32, FLOAT
            Some(2) | Some(5) => Some(8), // INT64, DOUBLE
            Some(3) => Some(12),          // INT96
            _ => None,                    // BYTE_ARRAY / FIXED_LEN_BYTE_ARRAY: variable here
        };
        if let Some(wd) = width {
            if let Some(n) = lens.iter().find(|&&n| n != wd) {
                return unsupported(format!("column statistic of {n} bytes for a {wd}-byte type"));
            }
        }
    }
    // pyarrow refuses a column chunk whose ColumnMetaData.type differs from
    // its schema leaf's physical type (for any column); parquet-rs ignores
    // the chunk's own field. Leaves = elements without children, in order.
    let leaf_types: Vec<Option<i64>> = w
        .children
        .iter()
        .zip(&w.types)
        .skip(1) // the root
        .filter(|(c, _)| c.unwrap_or(0) == 0)
        .map(|(_, t)| *t)
        .collect();
    if !leaf_types.is_empty() {
        for (k, ct) in w.chunk_types.iter().enumerate() {
            if *ct != leaf_types[k % leaf_types.len()] {
                return unsupported("column chunk type differs from its schema leaf type");
            }
        }
    }
    // Schema tree sanity BEFORE parquet-rs builds it (recursively, with
    // num_children-sized allocations): plausible fan-out and depth only.
    let n = w.children.len();
    let mut stack: Vec<i64> = Vec::new(); // remaining children per open group
    for (i, c) in w.children.iter().enumerate() {
        if let Some(top) = stack.last_mut() {
            *top -= 1;
        } else if i != 0 {
            break; // trailing elements: parquet-rs/pyarrow decide; tree is closed
        }
        match *c {
            Some(k) if k < 0 || k as usize > n => {
                return unsupported(format!("schema element with {k} children"));
            }
            Some(k) if k > 0 => {
                stack.push(k);
                if stack.len() > 64 {
                    return unsupported("schema nested more than 64 levels");
                }
            }
            _ => {}
        }
        while stack.last() == Some(&0) {
            stack.pop();
        }
    }
    Ok(())
}

pub(crate) struct Thrift<'a> {
    pub(crate) b: &'a [u8],
    pub(crate) pos: usize,
}

impl<'a> Thrift<'a> {
    fn byte(&mut self) -> DResult<u8> {
        let v = *self.b.get(self.pos).ok_or_else(|| DenseError::Corrupt("page header truncated".into()))?;
        self.pos += 1;
        Ok(v)
    }

    fn uvarint(&mut self) -> DResult<u64> {
        let mut v = 0u64;
        for shift in (0..64).step_by(7) {
            let b = self.byte()?;
            v |= ((b & 0x7f) as u64) << shift;
            if b & 0x80 == 0 {
                return Ok(v);
            }
        }
        corrupt("varint too long in page header")
    }

    pub(crate) fn zigzag(&mut self) -> DResult<i64> {
        let u = self.uvarint()?;
        Ok((u >> 1) as i64 ^ -((u & 1) as i64))
    }

    fn i32(&mut self) -> DResult<i32> {
        // pyarrow's thrift truncates the raw varint to 32 bits before zigzag;
        // a wider one would mean something different to it: refuse.
        let raw = self.uvarint()?;
        if raw >> 32 != 0 {
            return unsupported("page header i32 varint wider than 32 bits");
        }
        let raw = raw as u32;
        Ok((raw >> 1) as i32 ^ -((raw & 1) as i32))
    }

    fn skip_bytes(&mut self, n: u64) -> DResult<()> {
        let end = (self.pos as u64).checked_add(n).filter(|&e| e <= self.b.len() as u64);
        let Some(end) = end else {
            return corrupt("page header truncated");
        };
        self.pos = end as usize;
        Ok(())
    }

    /// Next field header of the current struct: (field id, type), or None at STOP.
    pub(crate) fn field(&mut self, last_id: &mut i16) -> DResult<Option<(i16, u8)>> {
        let h = self.byte()?;
        if h == 0 {
            return Ok(None);
        }
        let ty = h & 0x0f;
        let delta = (h >> 4) as i16;
        let id = if delta == 0 {
            i16::try_from(self.zigzag()?).map_err(|_| DenseError::Corrupt("field id".into()))?
        } else {
            last_id
                .checked_add(delta)
                .ok_or_else(|| DenseError::Corrupt("field id overflow in page header".into()))?
        };
        *last_id = id;
        Ok(Some((id, ty)))
    }

    pub(crate) fn skip(&mut self, ty: u8, depth: u32) -> DResult<()> {
        if depth > 32 {
            return corrupt("page header nested too deeply");
        }
        match ty {
            1 | 2 => Ok(()),                          // bool (value in the type nibble)
            3 => self.skip_bytes(1),                  // i8
            4..=6 => self.uvarint().map(|_| ()),      // i16 / i32 / i64
            7 => self.skip_bytes(8),                  // double
            8 => {
                let n = self.uvarint()?;
                if n > MAX_THRIFT_BINARY {
                    return unsupported(format!("thrift binary of {n} bytes"));
                }
                self.skip_bytes(n)
            }
            9 | 10 => {
                let h = self.byte()?;
                let n = if h >> 4 == 15 { self.uvarint()? } else { (h >> 4) as u64 };
                if n > MAX_THRIFT_CONTAINER {
                    return unsupported(format!("thrift container of {n} elements"));
                }
                let et = h & 0x0f;
                for _ in 0..n {
                    if et == 1 || et == 2 {
                        self.skip_bytes(1)?; // bools inside containers are one byte
                    } else {
                        self.skip(et, depth + 1)?;
                    }
                }
                Ok(())
            }
            11 => {
                let n = self.uvarint()?;
                if n > MAX_THRIFT_CONTAINER {
                    return unsupported(format!("thrift map of {n} entries"));
                }
                if n == 0 {
                    return Ok(());
                }
                let kv = self.byte()?;
                for _ in 0..n {
                    for t in [kv >> 4, kv & 0x0f] {
                        if t == 1 || t == 2 {
                            self.skip_bytes(1)?;
                        } else {
                            self.skip(t, depth + 1)?;
                        }
                    }
                }
                Ok(())
            }
            12 => {
                let mut last = 0i16;
                let mut seen = FieldSet::default();
                while let Some((id, t)) = self.field(&mut last)? {
                    seen.insert(id)?;
                    self.skip(t, depth + 1)?;
                }
                Ok(())
            }
            _ => corrupt(format!("unknown thrift type {ty} in page header")),
        }
    }

    fn bool_field(ty: u8) -> DResult<bool> {
        match ty {
            1 => Ok(true),
            2 => Ok(false),
            _ => corrupt("expected a bool field"),
        }
    }
}

pub(crate) const PAGE_DATA: i32 = 0;
pub(crate) const PAGE_INDEX: i32 = 1;
pub(crate) const PAGE_DICT: i32 = 2;
pub(crate) const PAGE_DATA_V2: i32 = 3;

pub(crate) const ENC_PLAIN: i32 = 0;
pub(crate) const ENC_PLAIN_DICTIONARY: i32 = 2;
pub(crate) const ENC_RLE: i32 = 3;
pub(crate) const ENC_RLE_DICTIONARY: i32 = 8;

#[derive(Debug, Default, Clone, PartialEq)]
pub struct PageHeader {
    pub page_type: i32,
    pub uncompressed: i32,
    pub compressed: i32,
    pub num_values: i32,
    pub encoding: i32,
    pub def_encoding: i32,
    pub rep_encoding: i32,
    // v2 only
    pub num_nulls: i32,
    pub def_len: i32,
    pub rep_len: i32,
    pub is_compressed: bool,
    /// Header size in bytes.
    pub header_len: usize,
}

/// Parse a thrift-compact PageHeader at the start of `b`.
pub fn parse_page_header(b: &[u8]) -> DResult<PageHeader> {
    let mut t = Thrift { b, pos: 0 };
    let mut h = PageHeader { page_type: -1, is_compressed: true, ..Default::default() };
    let (mut have_type, mut have_sizes) = (false, 0u8);
    // Each sub-header is parsed into its OWN slot; only the one matching
    // page_type is used afterwards (a stray sub-struct of another kind must
    // never override the real one -- that is what pyarrow does too).
    // Values: (num_values, encoding, def_enc / num_nulls, rep_enc / def_len,
    // rep_len, is_compressed), plus a bitmask of the fields present.
    #[derive(Default, Clone, Copy)]
    struct Sub {
        v: [i32; 6],
        is_compressed: Option<bool>,
        seen: u8,
    }
    let (mut dp, mut dict, mut v2): (Option<Sub>, Option<Sub>, Option<Sub>) = (None, None, None);
    let mut last = 0i16;
    let mut seen = FieldSet::default();
    while let Some((id, ty)) = t.field(&mut last)? {
        seen.insert(id)?;
        match (id, ty) {
            (1, 5) => {
                h.page_type = t.i32()?;
                have_type = true;
            }
            (2, 5) => {
                h.uncompressed = t.i32()?;
                have_sizes |= 1;
            }
            (3, 5) => {
                h.compressed = t.i32()?;
                have_sizes |= 2;
            }
            (5, 12) | (7, 12) | (8, 12) => {
                // thrift field id -> slot index in Sub.v
                let map: &[(i16, usize)] = match id {
                    5 => &[(1, 0), (2, 1), (3, 2), (4, 3)],    // num_values, encoding, def_enc, rep_enc
                    7 => &[(1, 0), (2, 1)],                    // num_values, encoding
                    _ => &[(1, 0), (4, 1), (2, 2), (5, 3), (6, 4), (3, 5)], // num_values, encoding, num_nulls, def_len, rep_len, num_rows
                };
                let mut sub = Sub::default();
                let mut l = 0i16;
                let mut sub_seen = FieldSet::default();
                while let Some((fid, fty)) = t.field(&mut l)? {
                    sub_seen.insert(fid)?;
                    if let Some(&(_, slot)) = map.iter().find(|(f, _)| *f == fid).filter(|_| fty == 5) {
                        sub.v[slot] = t.i32()?;
                        sub.seen |= 1 << slot;
                    } else if id == 8 && fid == 7 && (fty == 1 || fty == 2) {
                        sub.is_compressed = Some(Thrift::bool_field(fty)?);
                    } else {
                        t.skip(fty, 1)?;
                    }
                }
                match id {
                    5 => dp = Some(sub),
                    7 => dict = Some(sub),
                    _ => v2 = Some(sub),
                }
            }
            _ => t.skip(ty, 0)?,
        }
    }
    if !have_type || have_sizes != 3 {
        return corrupt("page header missing required fields");
    }
    // Any sub-header that is present must be complete (pyarrow's reader
    // fails on an incomplete one even when it belongs to another page type).
    for (sub, mask, what) in [(dp, 0b1111u8, "data_page_header"), (dict, 0b11, "dictionary_page_header"),
                              (v2, 0b111111, "data_page_header_v2")] {
        if let Some(s) = sub {
            if s.seen & mask != mask {
                return corrupt(format!("{what} missing required fields"));
            }
        }
    }
    let need = |sub: Option<Sub>, mask: u8, what: &str| -> DResult<Sub> {
        match sub {
            Some(s) if s.seen & mask == mask => Ok(s),
            _ => corrupt(format!("{what} page without its required sub-header fields")),
        }
    };
    match h.page_type {
        PAGE_DATA => {
            let s = need(dp, 0b1111, "DATA_PAGE")?;
            (h.num_values, h.encoding, h.def_encoding, h.rep_encoding) = (s.v[0], s.v[1], s.v[2], s.v[3]);
        }
        PAGE_DICT => {
            let s = need(dict, 0b11, "DICTIONARY_PAGE")?;
            (h.num_values, h.encoding) = (s.v[0], s.v[1]);
        }
        PAGE_DATA_V2 => {
            let s = need(v2, 0b111111, "DATA_PAGE_V2")?;
            (h.num_values, h.encoding, h.num_nulls, h.def_len, h.rep_len) = (s.v[0], s.v[1], s.v[2], s.v[3], s.v[4]);
            if s.v[5] < 0 {
                return corrupt("negative num_rows in DATA_PAGE_V2 header");
            }
            h.is_compressed = s.is_compressed.unwrap_or(true);
        }
        _ => {}
    }
    if h.uncompressed < 0 || h.compressed < 0 || h.num_values < 0 || h.def_len < 0 || h.rep_len < 0 || h.num_nulls < 0 {
        return corrupt("negative size in page header");
    }
    h.header_len = t.pos;
    if h.header_len > MAX_PAGE_HEADER {
        return unsupported(format!("page header of {} bytes", h.header_len));
    }
    Ok(h)
}

// ---------------------------------------------------------------------------
// RLE / bit-packed hybrid
// ---------------------------------------------------------------------------

#[derive(Debug, PartialEq)]
pub enum Run<'a> {
    Rle { value: u32, count: usize },
    /// `count` values (a multiple of 8, possibly more than the caller needs:
    /// the last group is padded), `bw` bits each, LSB-first.
    Packed { bytes: &'a [u8], count: usize },
}

pub struct Hybrid<'a> {
    data: &'a [u8],
    pos: usize,
    bw: u32,
    /// Reject a truncated final bit-packed run (pyarrow does, for levels).
    strict: bool,
}

impl<'a> Hybrid<'a> {
    pub fn new(data: &'a [u8], bw: u32) -> DResult<Self> {
        Self::with_strict(data, bw, true)
    }

    pub fn with_strict(data: &'a [u8], bw: u32, strict: bool) -> DResult<Self> {
        if bw > 32 {
            return corrupt(format!("bit width {bw}"));
        }
        Ok(Self { data, pos: 0, bw, strict })
    }

    pub fn next_run(&mut self) -> DResult<Option<Run<'a>>> {
        if self.pos >= self.data.len() {
            return Ok(None);
        }
        let mut t = Thrift { b: self.data, pos: self.pos };
        let h = t.uvarint()?;
        self.pos = t.pos;
        if h & 1 == 0 {
            let count = usize::try_from(h >> 1).map_err(|_| DenseError::Corrupt("run length".into()))?;
            if count == 0 || count > i32::MAX as usize {
                return corrupt(format!("RLE run of {count} values"));
            }
            let nb = self.bw.div_ceil(8) as usize;
            if self.pos + nb > self.data.len() {
                return corrupt("RLE run truncated");
            }
            let mut v = 0u32;
            for (i, &b) in self.data[self.pos..self.pos + nb].iter().enumerate() {
                v |= (b as u32) << (8 * i);
            }
            self.pos += nb;
            if self.bw < 32 && v >> self.bw != 0 {
                return corrupt("RLE value wider than its bit width");
            }
            Ok(Some(Run::Rle { value: v, count }))
        } else {
            let groups = usize::try_from(h >> 1).map_err(|_| DenseError::Corrupt("run length".into()))?;
            let run_len = || DenseError::Corrupt("run length".into());
            if groups == 0 || groups > (i32::MAX as usize) / 8 {
                return corrupt(format!("bit-packed run of {groups} groups"));
            }
            let want = groups.checked_mul(self.bw as usize).ok_or_else(run_len)?;
            let max_count = groups.checked_mul(8).ok_or_else(run_len)?;
            // A run whose declared length runs past the data is rejected
            // (pyarrow refuses those too); non-strict mode keeps whatever
            // whole values are present -- only used by unit tests.
            let have = want.min(self.data.len() - self.pos);
            if self.strict && have < want {
                return corrupt("bit-packed level run truncated");
            }
            let bytes = &self.data[self.pos..self.pos + have];
            self.pos += have;
            let count = if self.bw == 0 { max_count } else { (have * 8 / self.bw as usize).min(max_count) };
            Ok(Some(Run::Packed { bytes, count }))
        }
    }
}

/// Value `k` of a bit-packed run.
#[inline]
pub(crate) fn unpack(bytes: &[u8], bw: u32, k: usize) -> u32 {
    if bw == 0 {
        return 0;
    }
    let bit = k * bw as usize;
    let byte = bit / 8;
    let mut tmp = [0u8; 8];
    let n = (bytes.len() - byte).min(8);
    tmp[..n].copy_from_slice(&bytes[byte..byte + n]);
    let w = u64::from_le_bytes(tmp) >> (bit % 8);
    (w & ((1u64 << bw) - 1)) as u32
}

pub(crate) fn level_width(max: i16) -> u32 {
    if max <= 0 { 0 } else { 16 - (max as u16).leading_zeros() }
}

/// Every one of the first `n` definition levels must equal `max_def`.
#[cfg(test)]
fn check_def(data: &[u8], bw: u32, max_def: i16, n: usize) -> DResult<()> {
    check_def_stop(data, bw, max_def, n, &AtomicBool::new(false))
}

/// Polled every ~1M levels / 4096 runs so a cancel need not wait out a huge page.
#[inline]
fn poll(stop: &AtomicBool, tick: &mut u32) -> DResult<()> {
    *tick = tick.wrapping_add(1);
    if *tick & 0xFFF == 0 && stop.load(Ordering::Relaxed) {
        return Err(DenseError::Fetch(FetchError::Cancelled));
    }
    Ok(())
}

fn check_def_stop(data: &[u8], bw: u32, max_def: i16, n: usize, stop: &AtomicBool) -> DResult<()> {
    let want = max_def as u32;
    let mut h = Hybrid::with_strict(data, bw, true)?;
    let mut seen = 0usize;
    let mut tick = 0u32;
    while seen < n {
        poll(stop, &mut tick)?;
        match h.next_run()? {
            None => return corrupt(format!("definition levels end after {seen} of {n}")),
            Some(Run::Rle { value, count }) => {
                if value != want {
                    return unsupported("null or empty list in the dense column");
                }
                seen += count.min(n - seen);
            }
            Some(Run::Packed { bytes, count }) => {
                let take = count.min(n - seen);
                for k in 0..take {
                    if k & 0xF_FFFF == 0xF_FFFF && stop.load(Ordering::Relaxed) {
                        return Err(DenseError::Fetch(FetchError::Cancelled));
                    }
                    if unpack(bytes, bw, k) != want {
                        return unsupported("null or empty list in the dense column");
                    }
                }
                seen += take;
            }
        }
    }
    Ok(())
}

/// Repetition levels for values `first .. first+n` of the chunk: value `i`
/// must have level 0 (starts a row) iff `i % dim == 0`, else 1. This is what
/// proves every row has exactly `dim` values.
#[cfg(test)]
fn check_rep(data: &[u8], bw: u32, dim: u64, first: u64, n: usize) -> DResult<()> {
    check_rep_stop(data, bw, dim, first, n, &AtomicBool::new(false))
}

fn check_rep_stop(data: &[u8], bw: u32, dim: u64, first: u64, n: usize, stop: &AtomicBool) -> DResult<()> {
    let ragged = || unsupported::<()>("rows are not all `dim` long");
    let mut h = Hybrid::with_strict(data, bw, true)?;
    let mut i = first;
    let end = first + n as u64;
    let mut tick = 0u32;
    while i < end {
        poll(stop, &mut tick)?;
        match h.next_run()? {
            None => return corrupt(format!("repetition levels end at value {i} of {end}")),
            Some(Run::Rle { value, count }) => {
                let c = (count as u64).min(end - i);
                if c == 0 {
                    continue;
                }
                match value {
                    // c consecutive row starts: only possible with dim == 1.
                    0 => {
                        if i % dim != 0 || (c > 1 && dim != 1) {
                            return ragged();
                        }
                    }
                    // c continuations: must not cross a row start.
                    1 => {
                        let off = i % dim;
                        if off == 0 || off + c > dim {
                            return ragged();
                        }
                    }
                    _ => return ragged(),
                }
                i += c;
            }
            Some(Run::Packed { bytes, count }) => {
                let take = (count as u64).min(end - i) as usize;
                for k in 0..take {
                    if k & 0xF_FFFF == 0xF_FFFF && stop.load(Ordering::Relaxed) {
                        return Err(DenseError::Fetch(FetchError::Cancelled));
                    }
                    let lvl = unpack(bytes, bw, k);
                    let starts = (i + k as u64) % dim == 0;
                    if lvl != if starts { 0 } else { 1 } {
                        return ragged();
                    }
                }
                i += take as u64;
            }
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Chunk decode
// ---------------------------------------------------------------------------

/// Copy `n` dictionary-encoded values (indices in `data`) into `out`.
#[cfg(test)]
fn decode_dict(data: &[u8], dict: &[u8], elem: usize, n: usize, out: &mut [u8]) -> DResult<()> {
    decode_dict_stoppable(data, dict, elem, n, out, &AtomicBool::new(false))
}

/// The original one-value-at-a-time dictionary decoder, kept as the
/// reference `decode_dict_stoppable` is differentially tested against.
#[cfg(test)]
fn decode_dict_scalar(
    data: &[u8],
    dict: &[u8],
    elem: usize,
    n: usize,
    out: &mut [u8],
    stop: &AtomicBool,
) -> DResult<()> {
    let Some((&bw, rest)) = data.split_first() else {
        return corrupt("dictionary page data is empty");
    };
    let n_dict = dict.len() / elem;
    let mut h = Hybrid::new(rest, bw as u32)?;
    let mut w = 0usize;
    let put = |idx: u32, w: usize, out: &mut [u8]| -> DResult<()> {
        let i = idx as usize;
        if i >= n_dict {
            return corrupt(format!("dictionary index {i} >= dictionary size {n_dict}"));
        }
        out[w * elem..(w + 1) * elem].copy_from_slice(&dict[i * elem..(i + 1) * elem]);
        Ok(())
    };
    while w < n {
        match h.next_run()? {
            None => return corrupt(format!("dictionary indices end after {w} of {n}")),
            Some(Run::Rle { value, count }) => {
                let c = count.min(n - w);
                for _ in 0..c {
                    if w & 0xF_FFFF == 0 && stop.load(Ordering::Relaxed) {
                        return Err(DenseError::Fetch(FetchError::Cancelled));
                    }
                    put(value, w, out)?;
                    w += 1;
                }
            }
            Some(Run::Packed { bytes, count }) => {
                let c = count.min(n - w);
                for k in 0..c {
                    if w & 0xF_FFFF == 0 && stop.load(Ordering::Relaxed) {
                        return Err(DenseError::Fetch(FetchError::Cancelled));
                    }
                    put(unpack(bytes, bw as u32, k), w, out)?;
                    w += 1;
                }
            }
        }
    }
    Ok(())
}

/// Bit-packed dictionary indices unpacked per batch, then range-checked and
/// gathered together (a multiple of 8: one bit-packed group is 8 values).
const DICT_BATCH: usize = 1024;
/// Most values an RLE fill writes between checks of the stop flag.
const DICT_FILL_STEP: usize = 1 << 16;

/// Unpack the 8 `BW`-bit values of one bit-packed group starting at `src[0]`
/// (LSB first). `src` must hold at least `BW * 7 / 8 + 8` bytes so that every
/// value can be read with one unaligned 8-byte load.
#[inline(always)]
fn unpack8<const BW: usize>(src: &[u8], out: &mut [u32]) {
    let mask = if BW >= 32 { u32::MAX as u64 } else { (1u64 << BW) - 1 };
    for (j, o) in out[..8].iter_mut().enumerate() {
        let bit = j * BW;
        let w = u64::from_le_bytes(src[bit / 8..bit / 8 + 8].try_into().unwrap());
        *o = ((w >> (bit % 8)) & mask) as u32;
    }
}

/// Groups `g0 .. g0 + out.len() / 8` of a bit-packed run of `BW`-bit values
/// into `out`. A group too close to the end of `bytes` for the 8-byte loads
/// is copied into a zero-padded buffer first (bytes missing from a short run
/// read as zero bits, as `unpack` treats them).
#[inline(never)]
fn unpack_groups<const BW: usize>(bytes: &[u8], g0: usize, out: &mut [u32]) {
    let need = BW * 7 / 8 + 8;
    for (gi, o) in out.chunks_exact_mut(8).enumerate() {
        let s = (g0 + gi) * BW;
        if s + need <= bytes.len() {
            unpack8::<BW>(&bytes[s..], o);
        } else {
            let mut pad = [0u8; 40];
            let have = bytes.len().saturating_sub(s).min(BW);
            if have > 0 {
                pad[..have].copy_from_slice(&bytes[s..s + have]);
            }
            unpack8::<BW>(&pad, o);
        }
    }
}

/// `unpack_groups` for a run-time bit width in 1..=32 (one monomorphised
/// unpacker per width, so every shift and mask is a constant).
fn unpack_groups_bw(bw: u32, bytes: &[u8], g0: usize, out: &mut [u32]) {
    macro_rules! by_width {
        ($($w:literal)*) => {
            match bw {
                $($w => unpack_groups::<$w>(bytes, g0, out),)*
                _ => unreachable!("bit width {bw} outside 1..=32"),
            }
        };
    }
    by_width!(1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26 27 28 29 30 31 32);
}

/// `out[j] = dict[idx[j]]` for values of `E` bytes. Every index must be in
/// range: the caller has checked them.
#[inline(always)]
fn gather_fixed<const E: usize>(idx: &[u32], dict: &[u8], out: &mut [u8]) {
    let (d, _) = dict.as_chunks::<E>();
    let (o, _) = out.as_chunks_mut::<E>();
    debug_assert!(o.len() == idx.len() && idx.iter().all(|&i| (i as usize) < d.len()));
    for (o, &i) in o.iter_mut().zip(idx) {
        // SAFETY: the caller checked every index against the dictionary size.
        *o = unsafe { *d.get_unchecked(i as usize) };
    }
}

/// Gather `idx` (all in range) from `dict` into `out`, `elem` bytes each.
fn gather(idx: &[u32], dict: &[u8], elem: usize, out: &mut [u8]) {
    match elem {
        2 => gather_fixed::<2>(idx, dict, out),
        4 => gather_fixed::<4>(idx, dict, out),
        8 => gather_fixed::<8>(idx, dict, out),
        _ => {
            for (o, &i) in out.chunks_exact_mut(elem).zip(idx) {
                let i = i as usize;
                o.copy_from_slice(&dict[i * elem..(i + 1) * elem]);
            }
        }
    }
}

/// Fill `out` with copies of the `elem`-byte value `v`.
fn fill(v: &[u8], elem: usize, out: &mut [u8]) {
    match elem {
        2 => out.as_chunks_mut::<2>().0.fill(v.try_into().unwrap()),
        4 => out.as_chunks_mut::<4>().0.fill(v.try_into().unwrap()),
        8 => out.as_chunks_mut::<8>().0.fill(v.try_into().unwrap()),
        _ => out.chunks_exact_mut(elem).for_each(|o| o.copy_from_slice(v)),
    }
}

/// Copy `n` dictionary-encoded values (indices in `data`) into `out`,
/// checking `stop` every few thousand values.
///
/// Bit-packed runs are unpacked a batch at a time, the batch's indices are
/// range-checked together, then gathered with fixed-size copies; RLE runs
/// are fills. Output and errors match `decode_dict_scalar` (the
/// value-at-a-time reference) on every input: the first out-of-range index
/// in stream order is the one reported, runs past the first `n` values are
/// ignored, and run-level errors surface in the same order.
pub(crate) fn decode_dict_stoppable(
    data: &[u8],
    dict: &[u8],
    elem: usize,
    n: usize,
    out: &mut [u8],
    stop: &AtomicBool,
) -> DResult<()> {
    let Some((&bw, rest)) = data.split_first() else {
        return corrupt("dictionary page data is empty");
    };
    let n_dict = dict.len() / elem;
    let dict = &dict[..n_dict * elem];
    let mut h = Hybrid::new(rest, bw as u32)?;
    let bw = bw as u32;
    let bad = |i: u32| DenseError::Corrupt(format!("dictionary index {i} >= dictionary size {n_dict}"));
    let cancelled = || Err(DenseError::Fetch(FetchError::Cancelled));
    // When the dictionary covers every value a `bw`-bit index can hold, no
    // index can be out of range.
    let all_in_range = bw < 32 && (1usize << bw) <= n_dict;
    let mut idx = [0u32; DICT_BATCH];
    let mut w = 0usize;
    while w < n {
        let run = h.next_run()?;
        if stop.load(Ordering::Relaxed) && run.is_some() {
            return cancelled();
        }
        // A bit-packed run of 0-bit values is a run of index 0.
        let run = match run {
            Some(Run::Packed { count, .. }) if bw == 0 => Some(Run::Rle { value: 0, count }),
            r => r,
        };
        match run {
            None => return corrupt(format!("dictionary indices end after {w} of {n}")),
            Some(Run::Rle { value, count }) => {
                let c = count.min(n - w);
                if value as usize >= n_dict {
                    return Err(bad(value));
                }
                let v = &dict[value as usize * elem..(value as usize + 1) * elem];
                for piece in out[w * elem..(w + c) * elem].chunks_mut(DICT_FILL_STEP * elem) {
                    if stop.load(Ordering::Relaxed) {
                        return cancelled();
                    }
                    fill(v, elem, piece);
                }
                w += c;
            }
            Some(Run::Packed { bytes, count }) => {
                let c = count.min(n - w);
                let mut k = 0usize;
                while k < c {
                    if stop.load(Ordering::Relaxed) {
                        return cancelled();
                    }
                    let m = (c - k).min(DICT_BATCH);
                    // k is a multiple of 8 here (DICT_BATCH is), so the batch
                    // starts on a group boundary.
                    let groups = m.div_ceil(8);
                    unpack_groups_bw(bw, bytes, k / 8, &mut idx[..groups * 8]);
                    let ids = &idx[..m];
                    if !all_in_range {
                        let max = ids.iter().copied().fold(0u32, u32::max);
                        if max as usize >= n_dict {
                            let first = *ids.iter().find(|&&i| i as usize >= n_dict).unwrap();
                            return Err(bad(first));
                        }
                    }
                    gather(ids, dict, elem, &mut out[w * elem..(w + m) * elem]);
                    k += m;
                    w += m;
                }
            }
        }
    }
    Ok(())
}

/// Values scanned per block by `first_nonfinite`: a block is reduced
/// without branches, and the scan stops at the first block holding a
/// NaN/inf.
const FINITE_BLOCK: usize = 256;

/// The exponent bits of a float of `elem` bytes (2: float16, 4: float32,
/// the only dense element types the plan accepts): a value is NaN or inf
/// exactly when all of them are set.
fn exponent_mask(elem: usize) -> u32 {
    match elem {
        2 => 0x7C00,
        4 => 0x7F80_0000,
        _ => unreachable!("finite check of {elem}-byte values"),
    }
}

/// Index of the first NaN/inf among the little-endian floats of `elem`
/// bytes in `bytes`, or None when all are finite. Masking the exponent bits
/// and taking the maximum flags a block at once: the masked value equals the
/// mask only for a NaN or an inf, and nothing masked is larger.
pub(crate) fn first_nonfinite(bytes: &[u8], elem: usize) -> Option<usize> {
    fn scan<const E: usize, T: Copy + Ord + Default + std::ops::BitAnd<Output = T>>(
        bytes: &[u8],
        mask: T,
        load: impl Fn([u8; E]) -> T,
    ) -> Option<usize> {
        let (vals, _) = bytes.as_chunks::<E>();
        for (b, block) in vals.chunks(FINITE_BLOCK).enumerate() {
            let top = block.iter().fold(T::default(), |a, v| a.max(load(*v) & mask));
            if top == mask {
                let i = block.iter().position(|v| load(*v) & mask == mask).unwrap();
                return Some(b * FINITE_BLOCK + i);
            }
        }
        None
    }
    let m = exponent_mask(elem);
    match elem {
        2 => scan::<2, u16>(bytes, m as u16, u16::from_le_bytes),
        4 => scan::<4, u32>(bytes, m, u32::from_le_bytes),
        _ => unreachable!("finite check of {elem}-byte values"),
    }
}

/// Upper bound on a sane decompressed data page holding `n` values: the
/// values themselves (PLAIN `n*elem`, or dictionary indices -- at most a
/// few bytes each even as 1-value RLE runs) plus both level streams (each
/// at most ~6 bytes per value as 1-value runs) plus headers/prefixes. Keeps
/// a header that LIES about its size from allocating gigabytes.
pub(crate) fn page_cap(n: usize, elem: usize) -> usize {
    n.saturating_mul(elem.max(6) + 12).saturating_add(256)
}


/// The next length-prefixed level stream of a v1 data page, starting at `*p`:
/// its byte range in `page`, with `*p` moved past it.
pub(crate) fn take_levels(page: &[u8], p: &mut usize) -> DResult<(usize, usize)> {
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
}

/// Where the level streams at the start of a v1 data page end (repetition,
/// then definition if `has_def`), or None if they do not fit in `page`.
pub(crate) fn v1_levels_end(page: &[u8], has_def: bool) -> Option<usize> {
    let mut p = 0usize;
    take_levels(page, &mut p).ok()?;
    if has_def {
        take_levels(page, &mut p).ok()?;
    }
    Some(p)
}

/// Resize `v` to exactly `len` bytes, failing cleanly (not aborting the
/// process) if the allocation is refused.
pub(crate) fn sized(v: &mut Vec<u8>, len: usize) -> DResult<()> {
    if len > v.len() {
        v.try_reserve(len - v.len())
            .map_err(|_| DenseError::Unsupported(format!("cannot allocate {len} bytes for a page")))?;
    }
    v.resize(len, 0);
    Ok(())
}

/// Decode one column chunk (`buf` = its bytes) into `out`, which is exactly
/// `chunk.n_rows * dim * elem` bytes: the chunk's rows of the output matrix.
/// `scratch` is reused for decompression.
pub fn decode_chunk(plan: &DensePlan, chunk: &ChunkPlan, buf: &[u8], out: &mut [u8], scratch: &mut Vec<u8>) -> DResult<()> {
    decode_chunk_stoppable(plan, chunk, buf, out, scratch, false, &AtomicBool::new(false), &DecodeStats::default())
        .map(|_| ())
}

/// Decode a chunk, checking for cancellation between pages and recording
/// page counts in `stats`.
///
/// With `check_finite`, return the index of the first NaN/inf, or None
/// if all values are finite. PLAIN pages are checked as they decode.
/// Dictionary-encoded pages need checking only if their dictionary
/// contains non-finite values, ensuring unused entries do not fail the
/// check. Once a NaN/inf is found, decoding continues without checks.
#[allow(clippy::too_many_arguments)]
pub fn decode_chunk_stoppable(
    plan: &DensePlan,
    chunk: &ChunkPlan,
    buf: &[u8],
    out: &mut [u8],
    scratch: &mut Vec<u8>,
    check_finite: bool,
    stop: &AtomicBool,
    stats: &DecodeStats,
) -> DResult<Option<u64>> {
    let elem = plan.elem;
    let total = chunk.num_values;
    if out.len() as u64 != total * elem as u64 {
        return Err(DenseError::Corrupt("output slice does not match the chunk".into()));
    }
    let rep_bw = level_width(1);
    let def_bw = level_width(plan.max_def);
    let mut dict: Option<Vec<u8>> = None;
    // Whether the chunk's dictionary holds a NaN/inf (checked runs only).
    let mut dict_nonfinite = false;
    // First NaN/inf found so far (value index in the chunk).
    let mut bad: Option<u64> = None;
    let mut pos = 0usize;
    // Whether the previous page was a data page holding values (see the
    // empty-page rule below).
    let mut prev_nonempty_data = false;
    let mut done = 0u64; // values written so far

    while done < total {
        if stop.load(Ordering::Relaxed) {
            return Err(DenseError::Fetch(FetchError::Cancelled));
        }
        if pos >= buf.len() {
            return corrupt(format!("column chunk ends after {done} of {total} values"));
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
                // A dictionary larger than the chunk's own output would be
                // pointless; refuse it before allocating anything.
                if usize_u as u64 > chunk.num_values.saturating_mul(elem as u64).max(64) {
                    return unsupported("dictionary page larger than its column chunk's values");
                }
                let mut d = Vec::new();
                chunk.codec.decompress_vec(body, usize_u, &mut d)?;
                if d.len() != h.num_values as usize * elem {
                    return corrupt("dictionary page size does not match its value count");
                }
                if check_finite && first_nonfinite(&d, elem).is_some() {
                    dict_nonfinite = true;
                    DecodeStats::add(&stats.finite_dicts_nonfinite, 1);
                }
                dict = Some(d);
            }
            PAGE_INDEX => {
                prev_nonempty_data = false;
                continue;
            }
            PAGE_DATA | PAGE_DATA_V2 => {
                let n = h.num_values as usize;
                if n == 0 {
                    // pyarrow reads exactly one shape of mid-chunk empty data
                    // page correctly (and its own writer emits it): a single
                    // empty page at a row boundary right after a non-empty
                    // data page. As the first page of a chunk (even after a
                    // dictionary/index page), after another empty page, or
                    // mid-row, pyarrow drops the rest of the row group or
                    // errors -- never ours (measured, batch-size independent).
                    if !(prev_nonempty_data && done % plan.dim == 0) {
                        return unsupported("empty data page where pyarrow would drop or reject data");
                    }
                    // ... and it is otherwise validated exactly like any
                    // other page below (pyarrow decodes it fully too).
                }
                prev_nonempty_data = n > 0;
                if done + n as u64 > total {
                    return corrupt("pages hold more values than the column chunk");
                }
                // levels: (rep bytes, def bytes); values: decompressed bytes.
                let (rep, def, values): (&[u8], &[u8], &[u8]);
                // PLAIN values already decompressed straight into their place
                // in `out` (so `values` is empty and there is nothing to copy).
                let mut in_place = false;
                // Where this page's values go in `out`.
                let (dst_start, dst_end) = (done as usize * elem, (done as usize + n) * elem);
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
                        if usize_u > page_cap(n, elem) {
                            return unsupported(format!("page claims {usize_u} bytes for {n} values"));
                        }
                        // A v1 page compresses its levels and values together:
                        // [levels][values]. With PLAIN values those are the
                        // page's last n*elem bytes, so when the output already
                        // written before this page has room for the levels,
                        // decompress the whole page so that its values land
                        // exactly in place, then swap the level bytes out
                        // (into scratch) and the earlier output back in.
                        let lead = usize_u.checked_sub(n * elem);
                        let fits = chunk.codec.writes_in_place()
                            && h.encoding == ENC_PLAIN
                            && lead.is_some_and(|l| l <= dst_start);
                        if fits {
                            let lead = lead.unwrap();
                            sized(scratch, lead)?;
                            let region = &mut out[dst_start - lead..dst_end];
                            scratch.copy_from_slice(&region[..lead]);
                            chunk.codec.decompress_into(body, region)?;
                            region[..lead].swap_with_slice(&mut scratch[..]);
                            // Only when the level streams end exactly where the
                            // values begin is this the page's real layout; else
                            // decode the page whole, so any error is reported
                            // exactly as for any other page.
                            if v1_levels_end(scratch, plan.max_def > 0) == Some(lead) {
                                in_place = true;
                            } else {
                                chunk.codec.decompress_vec(body, usize_u, scratch)?;
                            }
                        } else {
                            chunk.codec.decompress_vec(body, usize_u, scratch)?;
                        }
                        &scratch[..]
                    };
                    let mut p = 0usize;
                    let (rs, re) = take_levels(page, &mut p)?; // max_rep == 1 always
                    let (ds, de) = if plan.max_def > 0 { take_levels(page, &mut p)? } else { (p, p) };
                    rep = &page[rs..re];
                    def = &page[ds..de];
                    values = &page[p..];
                } else {
                    if h.num_nulls != 0 {
                        return unsupported("null values in the dense column");
                    }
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
                        if vlen > page_cap(n, elem) {
                            return unsupported(format!("page claims {vlen} value bytes for {n} values"));
                        }
                        // v2 compresses the values on their own: PLAIN values
                        // of the right size decompress straight into place.
                        if chunk.codec.writes_in_place() && h.encoding == ENC_PLAIN && vlen == n * elem {
                            chunk.codec.decompress_into(vbody, &mut out[dst_start..dst_end])?;
                            in_place = true;
                            &[]
                        } else {
                            chunk.codec.decompress_vec(vbody, vlen, scratch)?;
                            &scratch[..]
                        }
                    };
                }

                check_rep_stop(rep, rep_bw, plan.dim, done, n, stop)?;
                if plan.max_def > 0 {
                    check_def_stop(def, def_bw, plan.max_def, n, stop)?;
                }
                let dst = &mut out[dst_start..dst_end];
                // Scan this page's values for a NaN/inf only while none is known.
                let check = check_finite && bad.is_none();
                // Where in `dst` a NaN/inf was found, if one was.
                let mut found: Option<usize> = None;
                let mut scanned = false;
                match h.encoding {
                    ENC_PLAIN if in_place => {
                        if check {
                            found = first_nonfinite(dst, elem);
                            scanned = true;
                        }
                    }
                    ENC_PLAIN => {
                        if values.len() != n * elem {
                            return corrupt(format!(
                                "PLAIN page holds {} value bytes for {n} values of {elem} bytes",
                                values.len()
                            ));
                        }
                        // In slices, so a cancel need not wait out a huge page;
                        // each slice is scanned right after its copy.
                        const STEP: usize = 64 << 20;
                        for (k, (d, v)) in dst.chunks_mut(STEP).zip(values.chunks(STEP)).enumerate() {
                            if stop.load(Ordering::Relaxed) {
                                return Err(DenseError::Fetch(FetchError::Cancelled));
                            }
                            d.copy_from_slice(v);
                            if check && found.is_none() {
                                found = first_nonfinite(d, elem).map(|i| k * STEP / elem + i);
                            }
                        }
                        scanned = check;
                    }
                    ENC_PLAIN_DICTIONARY | ENC_RLE_DICTIONARY => {
                        let d = dict.as_deref().ok_or_else(|| {
                            DenseError::Corrupt("dictionary-encoded page without a dictionary page".into())
                        })?;
                        decode_dict_stoppable(values, d, elem, n, dst, stop)?;
                        DecodeStats::add(&stats.dict_pages, 1);
                        DecodeStats::add(&stats.dict_values, n as u64);
                        if check {
                            if dict_nonfinite {
                                // The decoded values are exactly the entries
                                // this page's rows use.
                                found = first_nonfinite(dst, elem);
                                scanned = true;
                            } else {
                                DecodeStats::add(&stats.finite_dict_pages_skipped, 1);
                            }
                        }
                    }
                    e => return unsupported(format!("value encoding {e}")),
                }
                if scanned {
                    DecodeStats::add(&stats.finite_pages_scanned, 1);
                    DecodeStats::add(&stats.finite_values_scanned, n as u64);
                }
                if let Some(i) = found {
                    bad = Some(done + i as u64);
                }
                // Counted once the page has decoded.
                DecodeStats::add(
                    if in_place {
                        &stats.pages_in_place
                    } else if chunk.codec == Codec::Uncompressed || (h.page_type == PAGE_DATA_V2 && !h.is_compressed) {
                        &stats.pages_uncompressed
                    } else {
                        &stats.pages_via_scratch
                    },
                    1,
                );
                done += n as u64;
            }
            t => return unsupported(format!("page type {t}")),
        }
    }
    // After the last value: only index pages or empty data pages may follow.
    while pos < buf.len() {
        let h = parse_page_header(&buf[pos..])?;
        let end = (pos + h.header_len)
            .checked_add(h.compressed as usize)
            .filter(|&e| e <= buf.len())
            .ok_or_else(|| DenseError::Corrupt("page runs past its column chunk".into()))?;
        let empty_data = matches!(h.page_type, PAGE_DATA | PAGE_DATA_V2) && h.num_values == 0;
        if h.page_type != PAGE_INDEX && !empty_data {
            return unsupported(format!(
                "{} trailing bytes after the column chunk's last value",
                buf.len() - pos
            ));
        }
        pos = end;
    }
    Ok(bad)
}

// ---------------------------------------------------------------------------
// Fetch + decode, pipelined over row groups
// ---------------------------------------------------------------------------

/// How a chunk unit of a pipelined read finished: `Ok(None)` when it was
/// skipped or abandoned because the read was stopped.
pub(crate) type UnitResult<T> = DResult<Option<T>>;

/// Download ETag-pinned byte ranges and decode each as its bytes arrive.
/// Calls `done` as units complete and returns the number of units started.
///
/// Downloads and decoding overlap under three limits:
/// - `in_flight`: concurrent downloads per read.
/// - `decode_backlog_bytes`: downloaded bytes awaiting decoding.
/// - `decode_threads`: concurrent decodes across all reads on the fetcher.
///
/// Downloads retain their slots until backlog space is available.
/// `landed` signals when all downloads have released their slots,
/// even if decoding is still running.
///
/// On error, `stop` prevents new work. All active tasks are joined before
/// returning to prevent writes into caller buffers after return.
/// Panicked tasks are reported to `done` with `unit = usize::MAX`.
#[allow(clippy::too_many_arguments)]
pub(crate) async fn run_units<T, D, H>(
    f: &Arc<Fetcher>,
    url: &str,
    etag: &Option<String>,
    units: &[(u64, u64)],
    in_flight: usize,
    stop: &Arc<AtomicBool>,
    landed: Option<&Arc<crate::core::Landed>>,
    decode: D,
    mut done: H,
) -> usize
where
    T: Send + 'static,
    D: Fn(usize, &[u8], &mut Vec<u8>) -> DResult<T> + Send + Sync + 'static,
    H: FnMut(usize, UnitResult<T>),
{
    let decode = Arc::new(decode);
    let landing = landed.map(|flag| Arc::new(Landing { left: AtomicUsize::new(units.len()), flag: flag.clone() }));
    if units.is_empty() {
        if let Some(l) = &landing {
            l.flag.set();
        }
    }
    let slots = Arc::new(tokio::sync::Semaphore::new(in_flight.max(1)));
    let url: Arc<str> = Arc::from(url);
    // Units waiting for backlog room or a decode permit wait on this instead
    // of each polling `stop`: this loop alone watches the flag and wakes them.
    let woken = Arc::new(tokio::sync::Notify::new());
    let mut stop_seen = false;
    let mut set: JoinSet<(usize, UnitResult<T>)> = JoinSet::new();
    let mut next = 0usize;
    let on_join = |joined: Result<(usize, UnitResult<T>), tokio::task::JoinError>, done: &mut H| match joined {
        Ok((u, r)) => done(u, r),
        Err(e) => {
            stop.store(true, Ordering::Relaxed);
            done(usize::MAX, Err(DenseError::Corrupt(format!("chunk task failed: {e}"))));
        }
    };
    loop {
        if !stop_seen && stop.load(Ordering::Relaxed) {
            stop_seen = true;
            woken.notify_waiters();
        }
        if next < units.len() && !stop_seen {
            tokio::select! {
                biased;
                Some(j) = set.join_next(), if !set.is_empty() => on_join(j, &mut done),
                _ = crate::core::stopped(stop) => {}
                slot = slots.clone().acquire_owned() => {
                    let slot = slot.expect("download slots are never closed");
                    let u = next;
                    next += 1;
                    let (src, len) = units[u];
                    let (f, url, decode, stop, etag, woken, landing) = (
                        f.clone(), url.clone(), decode.clone(), stop.clone(), etag.clone(), woken.clone(),
                        landing.clone(),
                    );
                    set.spawn(async move {
                        (u, run_unit(f, &url, etag, src, len, slot, stop, woken, landing, u, decode).await)
                    });
                }
            }
        } else if stop_seen {
            match set.join_next().await {
                None => break,
                Some(j) => on_join(j, &mut done),
            }
        } else {
            tokio::select! {
                biased;
                j = set.join_next() => match j {
                    None => break,
                    Some(j) => on_join(j, &mut done),
                },
                _ = crate::core::stopped(stop) => {}
            }
        }
    }
    next
}

/// A read's units still to land, and the flag raised when none is left
/// (`run_units`'s `landed`).
struct Landing {
    left: AtomicUsize,
    flag: Arc<crate::core::Landed>,
}

/// Counts one running decode in `DecodeStats` while alive (a guard, so a
/// panicking decode is uncounted too).
struct Running<'a>(&'a crate::core::DecodeStats);

impl<'a> Running<'a> {
    fn start(st: &'a crate::core::DecodeStats) -> Self {
        let now = st.decodes_running.fetch_add(1, Ordering::Relaxed) + 1;
        st.peak_decodes.fetch_max(now, Ordering::Relaxed);
        Self(st)
    }
}

impl Drop for Running<'_> {
    fn drop(&mut self) {
        self.0.decodes_running.fetch_sub(1, Ordering::Relaxed);
    }
}

/// Resolves once `stop` is raised, as seen by `run_units` (which then wakes
/// every waiter on `woken`).
async fn stop_raised(stop: &AtomicBool, woken: &tokio::sync::Notify) {
    let wake = woken.notified();
    tokio::pin!(wake);
    // Registered before the flag is checked, so a wake-up that follows the
    // check is not missed.
    wake.as_mut().enable();
    if stop.load(Ordering::Relaxed) {
        return;
    }
    wake.await;
}

/// One unit of `run_units`: download, reserve backlog, free the download
/// slot, wait for a decode permit, release the backlog, decode.
#[allow(clippy::too_many_arguments)]
async fn run_unit<T, D>(
    f: Arc<Fetcher>,
    url: &str,
    etag: Option<String>,
    src: u64,
    len: u64,
    slot: tokio::sync::OwnedSemaphorePermit,
    stop: Arc<AtomicBool>,
    woken: Arc<tokio::sync::Notify>,
    landing: Option<Arc<Landing>>,
    u: usize,
    decode: Arc<D>,
) -> UnitResult<T>
where
    T: Send + 'static,
    D: Fn(usize, &[u8], &mut Vec<u8>) -> DResult<T> + Send + Sync + 'static,
{
    if stop.load(Ordering::Relaxed) {
        return Ok(None);
    }
    let clen = len as usize;
    // Reuse a staging buffer to avoid repeated allocation and page faults.
    // Decode only [0, clen) after a successful fetch overwrites it.
    let mut buf = f.staging.take(clen);
    // Use the actual buffer length for fetch bounds checking.
    let staged = Dest { addr: buf.as_mut_ptr() as usize, len: buf.len() as u64 };
    let opts = ReadOpts { stop: stop.clone(), if_match: etag };
    if let Err(e) = f.read_spans_opts(url, &[Span { src, len, dst: 0 }], staged, opts).await {
        f.staging.give(buf);
        return Err(e.into());
    }
    // Hold the bytes against the backlog BEFORE giving the download slot
    // back: while decoding is behind, this read's downloads wait here.
    let backlog = tokio::select! {
        p = f.backlog.clone().acquire_many_owned(f.backlog_units(len)) => p.expect("backlog is never closed"),
        _ = stop_raised(&stop, &woken) => {
            f.staging.give(buf);
            return Ok(None);
        }
    };
    f.stats.peak_backlog_bytes.fetch_max(f.backlog_in_use(), Ordering::Relaxed);
    drop(slot);
    if let Some(l) = &landing {
        if l.left.fetch_sub(1, Ordering::AcqRel) == 1 {
            l.flag.set();
        }
    }
    let permit = tokio::select! {
        p = f.decode.clone().acquire_owned() => p.expect("decode permits are never closed"),
        _ = stop_raised(&stop, &woken) => {
            f.staging.give(buf);
            return Ok(None);
        }
    };
    // The bytes now count against the decode bound instead: the backlog
    // only covers chunks still waiting to decode.
    drop(backlog);
    if stop.load(Ordering::Relaxed) {
        f.staging.give(buf);
        return Ok(None);
    }
    let f2 = f.clone();
    // Awaited to completion (never aborted), so the blocking closure is
    // finished before this task -- and the read -- end.
    tokio::task::spawn_blocking(move || {
        let _running = Running::start(&f2.stats);
        let mut scratch = f2.take_scratch();
        let r = decode(u, &buf[..clen], &mut scratch);
        f2.give_scratch(scratch);
        // Back to the pool only once decoding is done with it.
        f2.staging.give(buf);
        drop(permit);
        r
    })
    .await
    .map_err(|e| DenseError::Corrupt(format!("decode task failed: {e}")))?
    .map(Some)
}

/// Fetch every chunk of `plan` and decode it into `dest` (at least
/// `plan.nbytes()` bytes), pipelined as `run_units` describes: up to
/// `in_flight` chunks download at once while finished ones decode.
///
/// `check_finite`: also check that every decoded value of the file is
/// finite (see `decode_chunk_stoppable`). A NaN/inf does not stop the read:
/// it is reported as `DenseError::NonFinite`, naming the first such row,
/// once every chunk has decoded, and then `dest` holds the whole file.
///
/// On any other error `dest` contents are unspecified.
#[allow(clippy::too_many_arguments)]
pub async fn read_dense(
    f: Arc<Fetcher>,
    plan: Arc<DensePlan>,
    dest: Dest,
    in_flight: usize,
    check_finite: bool,
    stop: Arc<AtomicBool>,
    landed: Option<Arc<crate::core::Landed>>,
) -> DResult<u64> {
    let need = plan.nbytes();
    if dest.len < need {
        return Err(DenseError::Fetch(FetchError::Invalid(format!(
            "dest too small: need {need} bytes, buffer has {}",
            dest.len
        ))));
    }
    let row_bytes = plan.dim * plan.elem as u64;
    let units: Vec<(u64, u64)> = plan.chunks.iter().map(|c| (c.offset, c.len)).collect();
    let (p, s, f2) = (plan.clone(), stop.clone(), f.clone());
    let decode = move |ci: usize, buf: &[u8], scratch: &mut Vec<u8>| {
        let c = &p.chunks[ci];
        let out_off = c.row_start * row_bytes;
        let out_len = c.n_rows * row_bytes;
        // SAFETY: [out_off, out_off+out_len) lies inside dest (plan rows are
        // disjoint, prefix-summed, and sum to nbytes <= dest.len), only this
        // chunk writes it, and every decode is joined before read_dense
        // returns.
        let out = unsafe { std::slice::from_raw_parts_mut((dest.addr + out_off as usize) as *mut u8, out_len as usize) };
        let bad = decode_chunk_stoppable(&p, c, buf, out, scratch, check_finite, &s, &f2.stats)?;
        Ok(bad.map(|v| c.row_start + v / p.dim.max(1)))
    };
    let mut first_err: Option<DenseError> = None;
    // Smallest row holding a NaN/inf, over every chunk.
    let mut first_bad: Option<u64> = None;
    let started = run_units(&f, &plan.url, &plan.etag, &units, in_flight, &stop, landed.as_ref(), decode, |_, r: UnitResult<Option<u64>>| {
        if let Ok(Some(Some(row))) = r {
            first_bad = Some(first_bad.map_or(row, |b| b.min(row)));
        }
        if let Err(e) = r {
            // One flag for the whole read: an error in any chunk (or the
            // caller) stops new chunks AND the parts of chunks already
            // downloading.
            stop.store(true, Ordering::Relaxed);
            // Keep the first REAL error; a Cancelled part only echoes it (or
            // the caller's stop).
            let echo = matches!(e, DenseError::Fetch(FetchError::Cancelled));
            if first_err.is_none() && !echo {
                first_err = Some(e);
            }
        }
    })
    .await;
    match first_err {
        Some(e) => Err(e),
        // Stopped from outside (or chunks never ran): not a complete read.
        None if stop.load(Ordering::Relaxed) || started < plan.chunks.len() => {
            Err(DenseError::Fetch(FetchError::Cancelled))
        }
        None => match first_bad {
            Some(row) => Err(DenseError::NonFinite(format!(
                "{}: column `{}` has NaN/inf vector values (first at row {row}; row numbers count from 0 within this file)",
                plan.url, plan.column
            ))),
            None => Ok(need),
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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

    fn rle(value: u32, count: u64, bw: u32, out: &mut Vec<u8>) {
        uleb(count << 1, out);
        for i in 0..bw.div_ceil(8) {
            out.push((value >> (8 * i)) as u8);
        }
    }

    fn packed(vals: &[u32], bw: u32, out: &mut Vec<u8>) {
        assert_eq!(vals.len() % 8, 0);
        uleb(((vals.len() / 8) as u64) << 1 | 1, out);
        let mut acc = 0u128;
        let mut nbits = 0;
        for &v in vals {
            acc |= (v as u128) << nbits;
            nbits += bw;
            while nbits >= 8 {
                out.push(acc as u8);
                acc >>= 8;
                nbits -= 8;
            }
        }
        assert_eq!(nbits, 0);
    }

    #[test]
    fn first_nonfinite_finds_the_first_nan_or_inf_of_every_width() {
        // float16: exponent bits 0x7C00; float32: 0x7F80_0000.
        let h = |bits: &[u16]| bits.iter().flat_map(|b| b.to_le_bytes()).collect::<Vec<u8>>();
        let f = |v: &[f32]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
        assert_eq!(first_nonfinite(&[], 4), None);
        // the largest finite halves (and their negatives) pass; inf/NaN do not
        assert_eq!(first_nonfinite(&h(&[0x7BFF, 0xFBFF, 0x0001, 0x8000]), 2), None);
        assert_eq!(first_nonfinite(&h(&[0x3C00, 0x7C00]), 2), Some(1));
        assert_eq!(first_nonfinite(&h(&[0xFC00, 0x3C00]), 2), Some(0));
        assert_eq!(first_nonfinite(&h(&[0x3C00, 0x7E01]), 2), Some(1));
        assert_eq!(first_nonfinite(&f(&[f32::MAX, f32::MIN, f32::MIN_POSITIVE]), 4), None);
        assert_eq!(first_nonfinite(&f(&[1.0, f32::NEG_INFINITY]), 4), Some(1));
        // across block boundaries, and the first of several
        for n in [1usize, FINITE_BLOCK - 1, FINITE_BLOCK, FINITE_BLOCK + 1, 3 * FINITE_BLOCK + 7] {
            for bad in [0, n / 2, n - 1] {
                let mut v = vec![0.5f32; n];
                v[bad] = f32::NAN;
                if bad + 1 < n {
                    v[n - 1] = f32::INFINITY;
                }
                assert_eq!(first_nonfinite(&f(&v), 4), Some(bad), "n={n} bad={bad}");
            }
            assert_eq!(first_nonfinite(&f(&vec![0.5f32; n]), 4), None);
        }
    }

    #[test]
    fn hybrid_runs_roundtrip() {
        let mut d = Vec::new();
        rle(5, 3, 3, &mut d);
        packed(&[0, 1, 2, 3, 4, 5, 6, 7], 3, &mut d);
        let mut h = Hybrid::new(&d, 3).unwrap();
        assert_eq!(h.next_run().unwrap(), Some(Run::Rle { value: 5, count: 3 }));
        match h.next_run().unwrap() {
            Some(Run::Packed { bytes, count }) => {
                assert_eq!(count, 8);
                let got: Vec<u32> = (0..8).map(|k| unpack(bytes, 3, k)).collect();
                assert_eq!(got, vec![0, 1, 2, 3, 4, 5, 6, 7]);
            }
            r => panic!("{r:?}"),
        }
        assert_eq!(h.next_run().unwrap(), None);
    }

    #[test]
    fn rep_levels_accept_exact_rows_and_reject_ragged() {
        // dim 4, two rows: 0 1 1 1 | 0 1 1 1 -- as packed and as RLE runs.
        let lv = [0, 1, 1, 1, 0, 1, 1, 1];
        let mut p = Vec::new();
        packed(&lv, 1, &mut p);
        check_rep(&p, 1, 4, 0, 8).unwrap();
        let mut r = Vec::new();
        rle(0, 1, 1, &mut r);
        rle(1, 3, 1, &mut r);
        rle(0, 1, 1, &mut r);
        rle(1, 3, 1, &mut r);
        check_rep(&r, 1, 4, 0, 8).unwrap();
        // Same levels but dim 3 / 5: ragged.
        assert!(matches!(check_rep(&p, 1, 3, 0, 8), Err(DenseError::Unsupported(_))));
        assert!(matches!(check_rep(&r, 1, 5, 0, 8), Err(DenseError::Unsupported(_))));
        // A page that starts mid-row (first = 2): levels 1 1 0 1 1 1 0 1.
        let mut m = Vec::new();
        packed(&[1, 1, 0, 1, 1, 1, 0, 1], 1, &mut m);
        check_rep(&m, 1, 4, 2, 8).unwrap();
        assert!(check_rep(&m, 1, 4, 0, 8).is_err());
        // dim 1: a long run of zeros is fine.
        let mut z = Vec::new();
        rle(0, 100, 1, &mut z);
        check_rep(&z, 1, 1, 0, 100).unwrap();
        assert!(check_rep(&z, 1, 2, 0, 100).is_err());
        // RLE run of continuations crossing a row boundary.
        let mut x = Vec::new();
        rle(0, 1, 1, &mut x);
        rle(1, 4, 1, &mut x);
        assert!(check_rep(&x, 1, 4, 0, 5).is_err());
        // Levels that run out early are corrupt, not ragged.
        assert!(matches!(check_rep(&x, 1, 8, 0, 9), Err(DenseError::Corrupt(_))));
    }

    #[test]
    fn def_levels() {
        let mut d = Vec::new();
        rle(3, 10, 2, &mut d);
        check_def(&d, 2, 3, 10).unwrap();
        let mut n = Vec::new();
        rle(3, 4, 2, &mut n);
        packed(&[3, 3, 2, 3, 3, 3, 3, 3], 2, &mut n);
        assert!(matches!(check_def(&n, 2, 3, 12), Err(DenseError::Unsupported(_))));
        // The null sits past n: not looked at.
        check_def(&n, 2, 3, 6).unwrap();
    }

    #[test]
    fn dict_gather() {
        let dict: Vec<u8> = [10u32, 20, 30].iter().flat_map(|v| v.to_le_bytes()).collect();
        let mut data = vec![2u8];
        rle(2, 3, 2, &mut data);
        packed(&[0, 1, 2, 1, 0, 0, 0, 0], 2, &mut data);
        let mut out = vec![0u8; 5 * 4];
        decode_dict(&data, &dict, 4, 5, &mut out).unwrap();
        let got: Vec<u32> = out.chunks(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
        assert_eq!(got, vec![30, 30, 30, 10, 20]);
        let mut bad = vec![2u8];
        rle(3, 1, 2, &mut bad);
        assert!(decode_dict(&bad, &dict, 4, 1, &mut out[..4]).is_err());
    }

    /// xorshift64*: deterministic test randomness without a dependency.
    struct Rng(u64);

    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 >> 12;
            self.0 ^= self.0 << 25;
            self.0 ^= self.0 >> 27;
            self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
        }
        fn below(&mut self, n: u64) -> u64 {
            if n == 0 { 0 } else { self.next() % n }
        }
        fn chance(&mut self, pct: u64) -> bool {
            self.below(100) < pct
        }
    }

    /// A random, often adversarial, dictionary-index stream: a bit-width
    /// byte then RLE / bit-packed runs, with indices that may fall outside
    /// a dictionary of `n_dict`, plus occasional truncation or junk.
    fn random_index_stream(r: &mut Rng, bw: u32, n_dict: usize, n: usize) -> Vec<u8> {
        let mut d = vec![bw as u8];
        let lim = if bw >= 32 { u64::MAX >> 32 } else { (1u64 << bw) - 1 };
        let pick = |r: &mut Rng| -> u32 {
            let v = if r.chance(97) && n_dict > 0 { r.below(n_dict as u64) } else { r.below(lim + 1) };
            v.min(lim) as u32
        };
        let mut total = 0usize;
        let target = n + r.below(40) as usize;
        let runs = 1 + r.below(12);
        for _ in 0..runs {
            if total >= target && r.chance(70) {
                break;
            }
            match r.below(10) {
                0..=3 => {
                    let count = if r.chance(10) { 1 + r.below(5000) } else { 1 + r.below(40) };
                    rle(pick(r), count, bw, &mut d);
                    total += count as usize;
                }
                4..=8 => {
                    let groups = if r.chance(15) { 1 + r.below(400) } else { 1 + r.below(8) } as usize;
                    let vals: Vec<u32> = (0..groups * 8).map(|_| pick(r)).collect();
                    if bw == 0 {
                        uleb((groups as u64) << 1 | 1, &mut d);
                    } else {
                        packed(&vals, bw, &mut d);
                    }
                    total += groups * 8;
                }
                _ => {
                    // A raw header: RLE count 0, a huge run, or junk bytes.
                    match r.below(3) {
                        0 => uleb(0, &mut d),
                        1 => uleb(r.next() >> r.below(64), &mut d),
                        _ => (0..1 + r.below(6)).for_each(|_| d.push(r.next() as u8)),
                    }
                }
            }
        }
        if r.chance(15) && d.len() > 1 {
            let cut = 1 + r.below(d.len() as u64 - 1) as usize;
            d.truncate(cut);
        }
        if r.chance(5) {
            d[1..].iter_mut().for_each(|b| if r.chance(3) { *b = r.next() as u8 });
        }
        d
    }

    /// Fast and scalar dictionary decoders on one input: the same output
    /// bytes, or the same error.
    fn same_as_scalar(data: &[u8], dict: &[u8], elem: usize, n: usize, stop: bool) -> bool {
        let st = AtomicBool::new(stop);
        let init: Vec<u8> = (0..n * elem).map(|i| (i * 7 + 3) as u8).collect();
        let (mut a, mut b) = (init.clone(), init);
        let ra = decode_dict_stoppable(data, dict, elem, n, &mut a, &st);
        let rb = decode_dict_scalar(data, dict, elem, n, &mut b, &st);
        match (&ra, &rb) {
            (Ok(()), Ok(())) => assert!(a == b, "outputs differ: data {data:?} elem {elem} n {n}"),
            (Err(x), Err(y)) => assert_eq!(format!("{x:?}"), format!("{y:?}"), "data {data:?} elem {elem} n {n}"),
            _ => panic!("fast {ra:?} vs scalar {rb:?}: data {data:?} elem {elem} n {n}"),
        }
        ra.is_ok()
    }

    #[test]
    fn dict_fast_matches_scalar_on_random_streams() {
        let mut r = Rng(0x9E37_79B9_7F4A_7C15);
        let mut oks = 0;
        let cases = 30_000;
        for case in 0..cases {
            // Every legal width plus some over-wide (33..=40) and junk ones.
            let bw = match r.below(20) {
                0 => 33 + r.below(8) as u32,
                1 => r.below(256) as u32,
                _ => r.below(33) as u32,
            };
            let elem = [1, 2, 3, 4, 8, 16][r.below(6) as usize];
            let n_dict = match r.below(6) {
                0 => 0,
                1 if bw < 20 => 1usize << bw, // every index in range
                2 if bw < 20 && bw > 0 => (1usize << bw) - 1,
                _ => 1 + r.below(3000) as usize,
            };
            let mut dict: Vec<u8> = (0..n_dict * elem).map(|_| r.next() as u8).collect();
            if r.chance(5) {
                dict.extend((0..r.below(elem as u64)).map(|_| 0xEE)); // not a whole number of values
            }
            let n = match r.below(10) {
                0 => 0,
                1 => 1 + r.below(7) as usize,
                _ => r.below(3000) as usize,
            };
            let data = if r.chance(1) { Vec::new() } else { random_index_stream(&mut r, bw.min(32), n_dict, n) };
            let mut data = data;
            if !data.is_empty() {
                data[0] = bw as u8;
            }
            if same_as_scalar(&data, &dict, elem, n, false) {
                oks += 1;
            }
            if case % 16 == 0 {
                same_as_scalar(&data, &dict, elem, n, true);
            }
        }
        // Both outcomes must be well covered.
        assert!(oks > cases / 5 && oks < cases * 4 / 5, "{oks} of {cases} decoded");
    }

    #[test]
    fn dict_fast_matches_scalar_on_edge_streams() {
        let dict16: Vec<u8> = (0..300u16).flat_map(|v| (v * 3).to_le_bytes()).collect();
        let n_dict = 300;
        for bw in 0..=32u32 {
            let lim = if bw == 32 { u32::MAX } else { (1u64 << bw) as u32 - 1 };
            let small = |v: u32| v.min(lim);
            for n in [0usize, 1, 7, 8, 9, 1023, 1024, 1025, 3000] {
                // Exactly n, fewer and more values, in one packed run.
                for extra in [-9i64, -1, 0, 1, 8, 2000] {
                    let total = (n as i64 + extra).max(0) as usize;
                    let groups = total.div_ceil(8);
                    let vals: Vec<u32> = (0..groups * 8).map(|i| small((i * 37 % n_dict) as u32)).collect();
                    let mut d = vec![bw as u8];
                    if groups > 0 {
                        if bw == 0 {
                            uleb((groups as u64) << 1 | 1, &mut d);
                        } else {
                            packed(&vals, bw, &mut d);
                        }
                    }
                    same_as_scalar(&d, &dict16, 2, n, false);
                    // Truncated by one byte: rejected the same way.
                    if d.len() > 1 {
                        same_as_scalar(&d[..d.len() - 1], &dict16, 2, n, false);
                    }
                    // An out-of-range index at every position class.
                    if bw >= 9 && groups > 0 {
                        for at in [0, total.saturating_sub(1), total / 2, total.min(n).saturating_sub(1)] {
                            let mut v = vals.clone();
                            let last = v.len() - 1;
                            v[at.min(last)] = small(n_dict as u32 + at as u32);
                            let mut d = vec![bw as u8];
                            packed(&v, bw, &mut d);
                            same_as_scalar(&d, &dict16, 2, n, false);
                        }
                    }
                }
                // RLE runs: in range, out of range, wider than the width.
                for value in [0u32, 299, 300, lim] {
                    let mut d = vec![bw as u8];
                    rle(small(value), n as u64 + 3, bw, &mut d);
                    same_as_scalar(&d, &dict16, 2, n, false);
                    same_as_scalar(&d, &dict16, 2, n, true);
                }
            }
        }
        // Widths over 32 and an empty page.
        for bw in [33u8, 64, 255] {
            same_as_scalar(&[bw, 0, 0], &dict16, 2, 4, false);
        }
        same_as_scalar(&[], &dict16, 2, 4, false);
        // A huge RLE fill (crossing the stop-check step) of every elem size.
        for elem in [1usize, 2, 4, 8, 12] {
            let dict: Vec<u8> = (0..5 * elem).map(|i| i as u8).collect();
            let mut d = vec![3u8];
            rle(4, 300_000, 3, &mut d);
            assert!(same_as_scalar(&d, &dict, elem, 250_000, false));
        }
    }

    /// Single-thread throughput of the fast and scalar dictionary decoders on
    /// FineWeb-shaped pages (fp16 values, a dictionary of most fp16 bit
    /// patterns, bit-packed runs of 512 indices as Arrow writes them, a few
    /// RLE runs). Run with `cargo test --release -- --ignored --nocapture`.
    #[test]
    #[ignore]
    fn dict_decode_throughput() {
        let mut r = Rng(42);
        for n_dict in [30_000usize, 65_536] {
            let bw = usize::BITS - (n_dict - 1).leading_zeros();
            let dict: Vec<u8> = (0..n_dict * 2).map(|_| r.next() as u8).collect();
            // About one 1 MiB page of indices.
            let n = (8 << 20) / bw as usize / 512 * 512;
            let mut data = vec![bw as u8];
            let mut k = 0;
            while k < n {
                if r.chance(2) {
                    rle(r.below(n_dict as u64) as u32, 512, bw, &mut data);
                } else {
                    let vals: Vec<u32> = (0..512).map(|_| r.below(n_dict as u64) as u32).collect();
                    packed(&vals, bw, &mut data);
                }
                k += 512;
            }
            let stop = AtomicBool::new(false);
            let time = |f: &dyn Fn(&mut [u8]) -> DResult<()>| {
                let (reps, mut out) = (40, vec![0u8; n * 2]);
                f(&mut out).unwrap();
                let t = std::time::Instant::now();
                for _ in 0..reps {
                    f(&mut out).unwrap();
                }
                ((reps * n * 2) as f64 / t.elapsed().as_secs_f64() / 1e6, out)
            };
            let (fast, fast_out) = time(&|o| decode_dict_stoppable(&data, &dict, 2, n, o, &stop));
            let (scalar, scalar_out) = time(&|o| decode_dict_scalar(&data, &dict, 2, n, o, &stop));
            assert!(fast_out == scalar_out);
            println!("fp16, {n_dict}-entry dictionary ({bw}-bit indices), {n} values per page: \
                      fast {fast:.0} MB/s, scalar {scalar:.0} MB/s of output ({:.1}x)", fast / scalar);
        }
    }

    #[test]
    fn page_header_parse() {
        // PageHeader{type=0, uncompressed=100, compressed=100,
        //   data_page_header{num_values=8, encoding=0, def=3, rep=3}}
        let mut b = Vec::new();
        let i32f = |id_delta: u8, v: i32, b: &mut Vec<u8>| {
            b.push(id_delta << 4 | 5);
            uleb(((v << 1) ^ (v >> 31)) as u32 as u64, b);
        };
        i32f(1, 0, &mut b);
        i32f(1, 100, &mut b);
        i32f(1, 100, &mut b);
        b.push(2 << 4 | 12); // field 5 (delta 2), struct
        i32f(1, 8, &mut b);
        i32f(1, 0, &mut b);
        i32f(1, 3, &mut b);
        i32f(1, 3, &mut b);
        b.push(0); // end data_page_header
        b.push(0); // end PageHeader
        let n = b.len();
        b.extend_from_slice(&[0xAA; 4]); // body follows
        let h = parse_page_header(&b).unwrap();
        assert_eq!((h.page_type, h.uncompressed, h.compressed, h.num_values), (0, 100, 100, 8));
        assert_eq!((h.encoding, h.def_encoding, h.rep_encoding, h.header_len), (0, 3, 3, n));
        assert!(parse_page_header(&b[..n - 3]).is_err());
    }
}

/// read_dense through the fetcher's staging pool: buffers are reused across
/// reads of different files, so these check that a reused buffer never
/// leaks an earlier read's bytes into a later output. Test builds fill
/// every buffer `take` hands out with 0xAA, so any decode of bytes that
/// were not fetched for the current chunk fails or mismatches.
#[cfg(test)]
mod staging_pool_tests {
    use super::*;
    use crate::core::{FetchConfig, S3Settings};
    use parquet::data_type::FloatType;
    use parquet::file::properties::WriterProperties;
    use parquet::file::writer::SerializedFileWriter;
    use parquet::schema::parser::parse_message_type;

    struct Tmp(std::path::PathBuf);
    impl Drop for Tmp {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }
    fn tmpdir(tag: &str) -> Tmp {
        let d = std::env::temp_dir().join(format!("rust_fetch_pool_{tag}_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        Tmp(d)
    }

    /// Row-major [n, dim] float32 values, distinct per `seed`.
    fn values(n: usize, dim: usize, seed: u32) -> Vec<f32> {
        (0..n * dim)
            .map(|i| ((i as u32).wrapping_mul(2654435761) ^ seed.wrapping_mul(40503)) as f32 / 7.0)
            .collect()
    }

    /// An uncompressed parquet file with one list<float> column `e`, in
    /// `rgs` row groups of `n / rgs` rows each (n divisible by rgs).
    fn write_file(path: &std::path::Path, v: &[f32], n: usize, dim: usize, rgs: usize) {
        let schema = Arc::new(
            parse_message_type(
                "message s { optional group e (LIST) { repeated group list { optional float element; } } }",
            )
            .unwrap(),
        );
        let props = Arc::new(
            WriterProperties::builder()
                .set_dictionary_enabled(false)
                .set_data_page_row_count_limit(64)
                .set_write_batch_size(64)
                .build(),
        );
        let mut w = SerializedFileWriter::new(std::fs::File::create(path).unwrap(), schema, props).unwrap();
        let per = n / rgs;
        for g in 0..rgs {
            let vals = &v[g * per * dim..(g + 1) * per * dim];
            let def = vec![3i16; vals.len()];
            let rep: Vec<i16> = (0..vals.len()).map(|i| if i % dim == 0 { 0 } else { 1 }).collect();
            let mut rg = w.next_row_group().unwrap();
            let mut col = rg.next_column().unwrap().unwrap();
            col.typed::<FloatType>().write_batch(vals, Some(&def), Some(&rep)).unwrap();
            col.close().unwrap();
            rg.close().unwrap();
        }
        w.close().unwrap();
    }

    fn fetcher(cap: u64) -> Arc<Fetcher> {
        let cfg = FetchConfig { concurrency: 8, part_size: 1 << 14, staging_pool_bytes: cap, ..Default::default() };
        Arc::new(Fetcher::new(cfg, S3Settings::default()).unwrap())
    }

    async fn plan(f: &Arc<Fetcher>, url: &str) -> DResult<Arc<DensePlan>> {
        Ok(Arc::new(plan_dense(f, url, "e", None, Arc::new(AtomicBool::new(false))).await?))
    }

    async fn read_plan(f: &Arc<Fetcher>, plan: Arc<DensePlan>, stop: Arc<AtomicBool>) -> DResult<Vec<u8>> {
        let mut out = vec![0x55u8; plan.nbytes() as usize];
        let dest = Dest { addr: out.as_mut_ptr() as usize, len: out.len() as u64 };
        read_dense(f.clone(), plan, dest, 4, false, stop, None).await?;
        Ok(out)
    }

    async fn read(f: &Arc<Fetcher>, url: &str) -> DResult<Vec<u8>> {
        let p = plan(f, url).await?;
        read_plan(f, p, Arc::new(AtomicBool::new(false))).await
    }

    /// (url, expected output bytes) for a new n x dim file in `rgs` row groups.
    fn make(dir: &Tmp, name: &str, n: usize, dim: usize, rgs: usize, seed: u32) -> (String, Vec<u8>) {
        let v = values(n, dim, seed);
        let p = dir.0.join(name);
        write_file(&p, &v, n, dim, rgs);
        (p.to_str().unwrap().to_string(), v.iter().flat_map(|x| x.to_le_bytes()).collect())
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn reuse_across_files_of_every_size_is_byte_exact() {
        let d = tmpdir("reuse");
        let f = fetcher(1 << 30);
        // Big, then smaller and different, then bigger again, then many row groups.
        let files = [
            make(&d, "big.parquet", 2000, 48, 1, 1),
            make(&d, "small.parquet", 300, 48, 1, 2),
            make(&d, "tiny.parquet", 7, 5, 1, 3),
            make(&d, "bigger.parquet", 2400, 64, 1, 4),
            make(&d, "multi.parquet", 1200, 16, 6, 5),
            make(&d, "small2.parquet", 300, 48, 1, 6),
        ];
        for round in 0..3 {
            for (url, want) in &files {
                let got = read(&f, url).await.unwrap();
                assert!(got == *want, "{url} differs in round {round}");
            }
        }
        let (n, held) = f.staging.retained();
        assert!(n >= 1 && held > 0, "buffers were not kept: {n} / {held}");
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn failed_fetch_then_reuse() {
        let d = tmpdir("err");
        let f = fetcher(1 << 30);
        let (a, want_a) = make(&d, "a.parquet", 1000, 32, 1, 7);
        // b: a copy of a, so a reused buffer holds exactly the bytes a decode
        // of b would expect -- a decode after a failed fetch would "succeed".
        let b = d.0.join("b.parquet");
        std::fs::copy(&a, &b).unwrap();
        let b = b.to_str().unwrap().to_string();
        assert!(read(&f, &a).await.unwrap() == want_a);
        let pb = plan(&f, &b).await.unwrap();
        // Truncate b after planning: its chunk fetch must fail, and the read
        // must report that failure.
        let len = std::fs::metadata(&b).unwrap().len();
        std::fs::OpenOptions::new().write(true).open(&b).unwrap().set_len(len / 2).unwrap();
        let e = read_plan(&f, pb, Arc::new(AtomicBool::new(false))).await.unwrap_err();
        assert!(matches!(e, DenseError::Fetch(FetchError::Changed(_) | FetchError::Io(_))), "{e:?}");
        // The fetcher stays usable and exact.
        assert!(read(&f, &a).await.unwrap() == want_a);
        let (c, want_c) = make(&d, "c.parquet", 500, 32, 1, 8);
        assert!(read(&f, &c).await.unwrap() == want_c);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn transport_error_then_reuse() {
        use std::os::unix::fs::PermissionsExt;
        // Running as root, a mode-0 file is still readable: nothing to test.
        if std::fs::read("/proc/self/status").is_ok_and(|s| {
            String::from_utf8_lossy(&s).lines().any(|l| l.starts_with("Uid:") && l.split_whitespace().nth(1) == Some("0"))
        }) {
            return;
        }
        let d = tmpdir("io");
        let f = fetcher(1 << 30);
        let (a, want_a) = make(&d, "a.parquet", 1000, 32, 1, 12);
        // b: a copy of a whose version (ETag) stays the same but whose chunk
        // cannot be read -- a transport error, not a changed object.
        let b = d.0.join("b.parquet");
        std::fs::copy(&a, &b).unwrap();
        assert!(read(&f, &a).await.unwrap() == want_a);
        let pb = plan(&f, b.to_str().unwrap()).await.unwrap();
        std::fs::set_permissions(&b, std::fs::Permissions::from_mode(0)).unwrap();
        let e = read_plan(&f, pb, Arc::new(AtomicBool::new(false))).await.unwrap_err();
        std::fs::set_permissions(&b, std::fs::Permissions::from_mode(0o644)).unwrap();
        assert!(matches!(e, DenseError::Fetch(FetchError::Io(_))), "{e:?}");
        assert!(read(&f, &a).await.unwrap() == want_a);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn pool_is_freed_with_the_fetcher() {
        let d = tmpdir("drop");
        let f = fetcher(1 << 30);
        let (a, want) = make(&d, "a.parquet", 1000, 32, 4, 13);
        assert!(read(&f, &a).await.unwrap() == want);
        assert!(f.staging.retained().0 > 0);
        // Once a read has returned, nothing else holds the fetcher (every
        // task is joined), so dropping the last handle drops its pool.
        let only = Arc::try_unwrap(f).unwrap_or_else(|_| panic!("a read left a fetcher handle behind"));
        drop(only);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn stopped_read_then_reuse() {
        let d = tmpdir("stop");
        let f = fetcher(1 << 30);
        let (a, want_a) = make(&d, "a.parquet", 1000, 32, 4, 9);
        let pa = plan(&f, &a).await.unwrap();
        let stop = Arc::new(AtomicBool::new(true));
        let e = read_plan(&f, pa, stop).await.unwrap_err();
        assert!(matches!(e, DenseError::Fetch(FetchError::Cancelled)), "{e:?}");
        assert!(read(&f, &a).await.unwrap() == want_a);
    }

    #[test]
    fn concurrent_reads_on_one_fetcher() {
        let d = tmpdir("conc");
        let files: Vec<(String, Vec<u8>)> = (0..6)
            .map(|i| make(&d, &format!("f{i}.parquet"), 300 + 150 * i, 24 + 8 * (i % 3), 1 + i % 3, 100 + i as u32))
            .collect();
        let rt = tokio::runtime::Builder::new_multi_thread().worker_threads(4).enable_all().build().unwrap();
        // A small cap too, so buffers are both reused and dropped under load.
        for cap in [1u64 << 30, 200_000] {
            let f = fetcher(cap);
            std::thread::scope(|s| {
                for t in 0..12 {
                    let (f, files, rt) = (&f, &files, &rt);
                    s.spawn(move || {
                        for k in 0..20 {
                            let (url, want) = &files[(t * 7 + k * 5) % files.len()];
                            let got = rt.block_on(read(f, url)).unwrap();
                            assert!(got == *want, "thread {t} iter {k}: {url} differs (cap {cap})");
                        }
                    });
                }
            });
            assert!(f.staging.retained().1 <= cap);
        }
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn pool_cap_is_honoured() {
        let d = tmpdir("cap");
        let (a, want) = make(&d, "a.parquet", 1000, 32, 1, 11);
        let chunk = plan(&fetcher(0), &a).await.unwrap().chunks[0].len;
        // Nothing kept at 0 or just under one chunk; exactly one chunk-sized
        // buffer kept once it fits, however roomy the cap.
        for (cap, n_kept) in [(0u64, 0usize), (chunk - 1, 0), (chunk, 1), (1 << 30, 1)] {
            let f = fetcher(cap);
            for _ in 0..3 {
                assert!(read(&f, &a).await.unwrap() == want);
            }
            let (n, held) = f.staging.retained();
            assert_eq!(n, n_kept, "cap {cap}");
            assert!(held <= cap);
            if n == 1 {
                assert_eq!(held, chunk, "capacity tracks the chunk length exactly");
            }
        }
    }
}

/// `run_units` scheduling: the decode bound, the backlog bound, and that a
/// unit's download slot is freed once its bytes land (so the next download
/// overlaps its decode). Served from an in-memory store that counts GETs.
#[cfg(test)]
mod pipeline_tests {
    use super::*;
    use crate::core::{FetchConfig, S3Settings};
    use object_store::memory::InMemory;
    use object_store::path::Path;
    use object_store::{GetOptions, ObjectStore, PutPayload};
    use std::sync::atomic::AtomicUsize;
    use std::time::{Duration, Instant};

    const UNIT: u64 = 64 << 10;
    const URL: &str = "/pipeline/data.bin";

    /// An in-memory store that counts GETs that have returned (their bytes
    /// are then in hand: InMemory serves them from memory).
    #[derive(Debug)]
    struct Counting {
        inner: InMemory,
        landed: Arc<AtomicUsize>,
    }

    impl std::fmt::Display for Counting {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            write!(f, "Counting")
        }
    }

    #[async_trait::async_trait]
    impl ObjectStore for Counting {
        async fn put_opts(&self, l: &Path, p: PutPayload, o: object_store::PutOptions) -> object_store::Result<object_store::PutResult> {
            self.inner.put_opts(l, p, o).await
        }
        async fn put_multipart_opts(&self, l: &Path, o: object_store::PutMultipartOptions) -> object_store::Result<Box<dyn object_store::MultipartUpload>> {
            self.inner.put_multipart_opts(l, o).await
        }
        async fn get_opts(&self, l: &Path, o: GetOptions) -> object_store::Result<object_store::GetResult> {
            let r = self.inner.get_opts(l, o).await?;
            self.landed.fetch_add(1, Ordering::SeqCst);
            Ok(r)
        }
        async fn delete(&self, l: &Path) -> object_store::Result<()> { self.inner.delete(l).await }
        fn list(&self, p: Option<&Path>) -> futures::stream::BoxStream<'static, object_store::Result<object_store::ObjectMeta>> { self.inner.list(p) }
        async fn list_with_delimiter(&self, p: Option<&Path>) -> object_store::Result<object_store::ListResult> { self.inner.list_with_delimiter(p).await }
        async fn copy(&self, a: &Path, b: &Path) -> object_store::Result<()> { self.inner.copy(a, b).await }
        async fn copy_if_not_exists(&self, a: &Path, b: &Path) -> object_store::Result<()> { self.inner.copy_if_not_exists(a, b).await }
    }

    struct Setup {
        f: Arc<Fetcher>,
        units: Vec<(u64, u64)>,
        landed: Arc<AtomicUsize>,
        data: Vec<u8>,
    }

    /// A fetcher whose local store holds `n` units of UNIT bytes at URL.
    async fn setup(n: usize, decode_threads: usize, backlog: u64) -> Setup {
        let cfg = FetchConfig {
            concurrency: 64,
            part_size: 1 << 20,
            decode_threads,
            decode_backlog_bytes: backlog,
            ..Default::default()
        };
        let f = Arc::new(Fetcher::new(cfg, S3Settings::default()).unwrap());
        let data: Vec<u8> = (0..n as u64 * UNIT).map(|i| (i.wrapping_mul(2654435761) >> 7) as u8).collect();
        let landed = Arc::new(AtomicUsize::new(0));
        let store = Counting { inner: InMemory::new(), landed: landed.clone() };
        store.inner.put(&Path::from("pipeline/data.bin"), PutPayload::from(data.clone())).await.unwrap();
        f.set_local_store(Arc::new(store));
        let units = (0..n as u64).map(|u| (u * UNIT, UNIT)).collect();
        Setup { f, units, landed, data }
    }

    fn no_stop() -> Arc<AtomicBool> {
        Arc::new(AtomicBool::new(false))
    }

    /// Run `units` with `decode`, returning every unit's result in order.
    async fn run<D>(s: &Setup, in_flight: usize, stop: &Arc<AtomicBool>, decode: D) -> (usize, Vec<UnitResult<Vec<u8>>>)
    where
        D: Fn(usize, &[u8], &mut Vec<u8>) -> DResult<Vec<u8>> + Send + Sync + 'static,
    {
        let mut got: Vec<UnitResult<Vec<u8>>> = (0..s.units.len()).map(|_| Ok(None)).collect();
        let started = run_units(&s.f, URL, &None, &s.units, in_flight, stop, None, decode, |u, r| {
            if r.is_err() {
                stop.store(true, Ordering::Relaxed);
            }
            got[u] = r;
        })
        .await;
        (started, got)
    }

    fn check_bytes(s: &Setup, got: &[UnitResult<Vec<u8>>]) {
        for (u, r) in got.iter().enumerate() {
            let b = r.as_ref().unwrap().as_ref().unwrap();
            assert!(b[..] == s.data[u * UNIT as usize..(u + 1) * UNIT as usize], "unit {u} bytes differ");
        }
    }

    /// Nothing is left reserved once a read returns.
    fn all_released(s: &Setup) {
        assert_eq!(s.f.backlog_in_use(), 0);
        assert_eq!(s.f.decode.available_permits(), s.f.cfg.decode_threads);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn decodes_never_exceed_decode_threads() {
        let s = setup(24, 2, 1 << 30).await;
        let active = Arc::new(AtomicUsize::new(0));
        let peak = Arc::new(AtomicUsize::new(0));
        let mk = || {
            let (a, p) = (active.clone(), peak.clone());
            move |_u: usize, buf: &[u8], _s: &mut Vec<u8>| {
                let now = a.fetch_add(1, Ordering::SeqCst) + 1;
                p.fetch_max(now, Ordering::SeqCst);
                std::thread::sleep(Duration::from_millis(15));
                a.fetch_sub(1, Ordering::SeqCst);
                Ok(buf.to_vec())
            }
        };
        // Two reads at once on one fetcher: the bound is per fetcher.
        let (stop1, stop2) = (no_stop(), no_stop());
        let ((n1, g1), (n2, g2)) = tokio::join!(run(&s, 8, &stop1, mk()), run(&s, 8, &stop2, mk()));
        assert_eq!((n1, n2), (24, 24));
        check_bytes(&s, &g1);
        check_bytes(&s, &g2);
        assert_eq!(peak.load(Ordering::SeqCst), 2, "decode concurrency must reach, and never pass, decode_threads");
        all_released(&s);
    }

    /// `landed` is raised once every unit has downloaded, while decodes still
    /// run: here every decode waits for it, so a flag raised only after the
    /// last decode would leave them all waiting (and the read never ends).
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn landed_is_raised_before_the_decodes_end() {
        let s = setup(6, 6, 1 << 30).await;
        let flag = Arc::new(crate::core::Landed::default());
        let saw = Arc::new(AtomicUsize::new(0));
        let (fl, sw) = (flag.clone(), saw.clone());
        let decode = move |_u: usize, buf: &[u8], _s: &mut Vec<u8>| {
            if fl.wait_for(Duration::from_secs(10)) {
                sw.fetch_add(1, Ordering::SeqCst);
            }
            Ok(buf.to_vec())
        };
        let stop = no_stop();
        let mut got: Vec<UnitResult<Vec<u8>>> = (0..s.units.len()).map(|_| Ok(None)).collect();
        let n = run_units(&s.f, URL, &None, &s.units, 8, &stop, Some(&flag), decode, |u, r| got[u] = r).await;
        assert_eq!(n, 6);
        check_bytes(&s, &got);
        assert!(flag.is_set());
        assert_eq!(saw.load(Ordering::SeqCst), 6, "every decode must see the flag raised before it ends");
        all_released(&s);
    }

    /// A read that is stopped before every unit has landed leaves `landed` alone;
    /// one with no units raises it at once.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn landed_not_raised_by_a_stopped_read() {
        let s = setup(6, 2, 1 << 30).await;
        let flag = Arc::new(crate::core::Landed::default());
        let stop = Arc::new(AtomicBool::new(true));
        let decode = |_u: usize, buf: &[u8], _s: &mut Vec<u8>| Ok(buf.to_vec());
        run_units(&s.f, URL, &None, &s.units, 2, &stop, Some(&flag), decode, |_, _r: UnitResult<Vec<u8>>| {}).await;
        assert!(!flag.is_set());
        let empty = Arc::new(crate::core::Landed::default());
        let decode = |_u: usize, buf: &[u8], _s: &mut Vec<u8>| Ok(buf.to_vec());
        run_units(&s.f, URL, &None, &[], 2, &no_stop(), Some(&empty), decode, |_, _r: UnitResult<Vec<u8>>| {}).await;
        assert!(empty.is_set());
    }

    /// Peak of (units downloaded) - (units decoded), seen at each decode start.
    async fn peak_undecoded(s: &Setup, in_flight: usize) -> usize {
        let decoded = Arc::new(AtomicUsize::new(0));
        let peak = Arc::new(AtomicUsize::new(0));
        let (d, p, landed) = (decoded.clone(), peak.clone(), s.landed.clone());
        let decode = move |_u: usize, buf: &[u8], _s: &mut Vec<u8>| {
            // Give downloads time to run ahead of this (slow) decoder.
            std::thread::sleep(Duration::from_millis(10));
            let pending = landed.load(Ordering::SeqCst) - d.load(Ordering::SeqCst);
            p.fetch_max(pending, Ordering::SeqCst);
            d.fetch_add(1, Ordering::SeqCst);
            Ok(buf.to_vec())
        };
        s.landed.store(0, Ordering::SeqCst);
        let (n, got) = run(s, in_flight, &no_stop(), decode).await;
        assert_eq!(n, s.units.len());
        check_bytes(s, &got);
        all_released(s);
        peak.load(Ordering::SeqCst)
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn backlog_bounds_downloaded_but_undecoded_bytes() {
        // Backlog of 3 units, 2 downloads in flight, 1 decode thread: at most
        // 3 units wait to decode, 1 decodes, plus 2 landed ones holding their
        // download slot while they wait for backlog room.
        let s = setup(20, 1, 3 * UNIT).await;
        let bounded = peak_undecoded(&s, 2).await;
        assert!(bounded <= 3 + 1 + 2, "{bounded} units downloaded but not decoded");
        assert!(s.f.stats.peak_backlog_bytes.load(Ordering::Relaxed) <= 3 * UNIT);
        // The same read with a roomy backlog runs far ahead of the decoder:
        // the bound above is what held it back.
        let s = setup(20, 1, 1 << 30).await;
        let free = peak_undecoded(&s, 2).await;
        assert!(free > 3 + 1 + 2, "downloads did not run ahead without a backlog bound ({free})");
        // A backlog smaller than one unit still lets units through, one at a time.
        let s = setup(6, 2, 0).await;
        assert!(peak_undecoded(&s, 4).await <= 1 + 2 + 4);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn decoding_chunks_do_not_hold_the_backlog() {
        // A backlog of one unit must not limit decodes to one at a time: a
        // unit hands its backlog room back when it starts decoding, so all
        // decode threads fill up.
        let s = setup(24, 4, UNIT).await;
        let active = Arc::new(AtomicUsize::new(0));
        let peak = Arc::new(AtomicUsize::new(0));
        let (a, p) = (active.clone(), peak.clone());
        let decode = move |_u: usize, buf: &[u8], _s: &mut Vec<u8>| {
            let now = a.fetch_add(1, Ordering::SeqCst) + 1;
            p.fetch_max(now, Ordering::SeqCst);
            std::thread::sleep(Duration::from_millis(20));
            a.fetch_sub(1, Ordering::SeqCst);
            Ok(buf.to_vec())
        };
        let (n, got) = run(&s, 8, &no_stop(), decode).await;
        assert_eq!(n, 24);
        check_bytes(&s, &got);
        assert_eq!(peak.load(Ordering::SeqCst), 4, "decodes held back by the backlog");
        assert_eq!(s.f.stats.peak_decodes.load(Ordering::Relaxed), 4);
        assert!(s.f.stats.peak_backlog_bytes.load(Ordering::Relaxed) <= UNIT);
        all_released(&s);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_chunk_larger_than_the_backlog_still_runs() {
        // Each unit is 64 KiB against a 1 KiB backlog: one waits at a time,
        // but every unit still downloads and decodes.
        let s = setup(8, 2, 1 << 10).await;
        let (n, got) = run(&s, 4, &no_stop(), |_u: usize, b: &[u8], _s: &mut Vec<u8>| Ok(b.to_vec())).await;
        assert_eq!(n, 8);
        check_bytes(&s, &got);
        all_released(&s);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn download_slot_is_freed_before_decode() {
        // One download slot. Unit 0's decode waits for unit 1's bytes to land:
        // that only happens if unit 0 gave its slot back before decoding.
        let s = setup(2, 2, 1 << 30).await;
        let landed = s.landed.clone();
        let decode = move |u: usize, buf: &[u8], _s: &mut Vec<u8>| {
            if u == 0 {
                let t = Instant::now();
                while landed.load(Ordering::SeqCst) < 2 {
                    if t.elapsed() > Duration::from_secs(10) {
                        return Err(DenseError::Corrupt("unit 1 never downloaded while unit 0 decoded".into()));
                    }
                    std::thread::sleep(Duration::from_millis(1));
                }
            }
            Ok(buf.to_vec())
        };
        let (n, got) = run(&s, 1, &no_stop(), decode).await;
        assert_eq!(n, 2);
        check_bytes(&s, &got);
        all_released(&s);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn stop_while_units_wait_releases_everything() {
        // One decode thread and a one-unit backlog: when unit 0's decode
        // raises stop, other units are waiting on the backlog and on their
        // downloads. All must be joined and every permit handed back.
        let s = setup(16, 1, UNIT).await;
        let stop = no_stop();
        let st = stop.clone();
        let decode = move |u: usize, buf: &[u8], _s: &mut Vec<u8>| {
            if u == 0 {
                std::thread::sleep(Duration::from_millis(30));
                st.store(true, Ordering::Relaxed);
            }
            Ok(buf.to_vec())
        };
        let t = Instant::now();
        let (n, _) = run(&s, 4, &stop, decode).await;
        assert!(n < 16, "stopped read still started every unit");
        // Waiters are woken by the stop, not left to time out.
        assert!(t.elapsed() < Duration::from_secs(5));
        all_released(&s);
        assert_eq!(s.f.stats.decodes_running.load(Ordering::Relaxed), 0);
        // The fetcher is fully usable afterwards.
        let (n, got) = run(&s, 4, &no_stop(), |_u: usize, b: &[u8], _s: &mut Vec<u8>| Ok(b.to_vec())).await;
        assert_eq!(n, 16);
        check_bytes(&s, &got);
        all_released(&s);
    }
}
