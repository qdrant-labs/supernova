//! Native `match_text` corpus scanning.
//!
//! `scan_packed` reproduces nova-bf's Qdrant word tokenization and Rust
//! lowercasing in a single pass over the string buffer, writing directly
//! into a bit-packed match grid while the GIL is released.
//!
//! Python supplies token boundary, lowercase, and Unicode case tables.
//! The tokenizer handles special lowercase rules (U+0130 and Final_Sigma).
//!
//! Hashes identify candidate tokens, but full token comparisons ensure
//! hash collisions cannot affect results.
//!
//! Python falls back to Arrow if the native implementation cannot
//! reproduce or verify the required semantics, including when an older
//! extension lacks required features.

use numpy::{PyArray2, PyArrayMethods, PyReadonlyArray1, PyUntypedArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

mod tokenizer;
use tokenizer::{hash_bytes, lower_into, token_eq, walk_row, Tables};

const N_CODEPOINTS: usize = 0x11_0000;

/// Owned per-codepoint tables used by GIL-free scans.
///
/// Owning the data prevents caller mutation or deallocation during a scan.
#[pyclass(frozen)]
pub struct ScanTables {
    alnum: Vec<u8>,
    lower: Vec<u32>,
    case: Vec<u8>,
}
#[pymethods]
impl ScanTables {
    #[new]
    fn new(
        alnum: PyReadonlyArray1<u8>,
        lower: PyReadonlyArray1<u32>,
        case: PyReadonlyArray1<u8>,
    ) -> PyResult<Self> {
        if alnum.len() != N_CODEPOINTS || lower.len() != N_CODEPOINTS || case.len() != N_CODEPOINTS {
            return Err(PyValueError::new_err(format!(
                "tables must have {N_CODEPOINTS} entries, got {}, {} and {}",
                alnum.len(),
                lower.len(),
                case.len()
            )));
        }
        let mut lower = lower.as_slice()?.to_vec();
        // Surrogate inputs never decode, so their (identity) entries are unused;
        // every entry a valid scalar value can reach must be one too.
        if let Some(cp) = lower.iter().enumerate().position(|(i, &c)| {
            !(0xD800..0xE000).contains(&i) && (c > 0x10FFFF || (0xD800..0xE000).contains(&c))
        }) {
            return Err(PyValueError::new_err(format!(
                "lower[U+{cp:04X}] is not a Unicode scalar value"
            )));
        }

        // The two codepoints whose lowercase the one-codepoint table cannot
        // express; `tokenizer::special_lower` handles them.
        lower[0x0130] = tokenizer::SPECIAL;
        lower[0x03A3] = tokenizer::SPECIAL;

        Ok(Self {
            alnum: alnum.as_slice()?.to_vec(),
            lower,
            case: case.as_slice()?.to_vec(),
        })
    }
}

impl ScanTables {
    /// Borrow the owned tables for tokenization.
    fn view(&self) -> Tables<'_> {
        Tables::new(&self.alnum, &self.lower, &self.case)
    }
}
/// Query vocabulary with a bit filter in front of an open-addressed hash table.
///
/// Vocabulary entries are stored as raw bytes because Arrow compares the
/// lowered corpus token against the provided value set verbatim.
///
/// The bit filter and hash table only narrow candidate matches. Every candidate
/// is confirmed by `token_eq`, so neither filter nor hash collisions can change
/// the result.
#[pyclass(frozen)]
pub struct ScanVocab {
    /// Vocabulary entries in caller order.
    tokens: Vec<Vec<u8>>,

    /// `slot -> (hash tag, token index + 1)`; index 0 marks an empty slot.
    slots: Vec<(u32, u32)>,

    mask: usize,
    filter: Vec<u64>,
    fmask: u64,
    min_len: usize,
    max_len: usize,
}

#[pymethods]
impl ScanVocab {
    #[new]
    fn new(tokens: Vec<Vec<u8>>) -> PyResult<Self> {
        if tokens.is_empty() {
            return Err(PyValueError::new_err("empty vocabulary"));
        }
        if tokens.len() >= u32::MAX as usize {
            return Err(PyValueError::new_err("vocabulary too large"));
        }
        if tokens.iter().any(|t| t.is_empty()) {
            // Empty tokens cannot be produced by the native walk.
            return Err(PyValueError::new_err(
                "an empty vocabulary token cannot be served by the native scan",
            ));
        }

        let min_len = tokens.iter().map(|t| t.len()).min().unwrap();
        let max_len = tokens.iter().map(|t| t.len()).max().unwrap();

        // Keep the hash table at load factor <= 1/4.
        let mut cap = 16usize;
        while cap < tokens.len() * 4 {
            cap <<= 1;
        }
        let mut slots = vec![(0u32, 0u32); cap];

        // Small bit filter avoids most hash-table probes.
        let mut fbits = 1024usize;
        while fbits < tokens.len() * 32 && fbits < (1 << 20) {
            fbits <<= 1;
        }
        let mut filter = vec![0u64; fbits / 64];
        let fmask = (fbits - 1) as u64;

        for (i, tok) in tokens.iter().enumerate() {
            let h = hash_bytes(tok);

            let b = h & fmask;
            filter[(b >> 6) as usize] |= 1u64 << (b & 63);

            let mut p = (h as usize) & (cap - 1);
            while slots[p].1 != 0 {
                p = (p + 1) & (cap - 1);
            }
            slots[p] = ((h >> 32) as u32, (i + 1) as u32);
        }

        Ok(Self {
            tokens,
            slots,
            mask: cap - 1,
            filter,
            fmask,
            min_len,
            max_len,
        })
    }

    /// Return the vocabulary size.
    fn __len__(&self) -> usize {
        self.tokens.len()
    }
}
impl ScanVocab {
    /// Return the vocabulary index matching the lowered form of `tok`.
    ///
    /// Length and the bit filter reject cheap misses before probing the
    /// hash table. Candidate matches are always confirmed by `token_eq`.
    #[inline(always)]
    fn lookup(&self, tok: &[u8], h: u64, low_len: usize, t: &Tables) -> Option<u32> {
        if low_len < self.min_len || low_len > self.max_len {
            return None;
        }

        let b = h & self.fmask;
        if (self.filter[(b >> 6) as usize] >> (b & 63)) & 1 == 0 {
            return None;
        }

        let tag = (h >> 32) as u32;
        let mut p = (h as usize) & self.mask;

        loop {
            let (sh, si) = self.slots[p];
            if si == 0 {
                return None;
            }

            if sh == tag {
                let cand = &self.tokens[(si - 1) as usize];
                if cand.len() == low_len && token_eq(tok, cand, t) {
                    return Some(si - 1);
                }
            }

            p = (p + 1) & self.mask;
        }
    }
}
/// Scan a string batch into a zeroed, bit-packed match grid.
///
/// `grid` is a potentially strided uint8 array of shape
/// `(n_tokens, ceil(n_rows / 8))`, matching `np.packbits(..., axis=1)`.
/// Row `r` maps to bit `7 - (r & 7)` of byte `r >> 3`.
/// Bits are only set, so unused padding bits remain zero.
///
/// `offsets` are relative to `values`; `valid` optionally marks null rows.
///
/// Releases the GIL and bypasses NumPy borrow tracking to allow threads
/// to fill disjoint column ranges of a shared grid. The caller must ensure
/// exclusive access to the bytes written by this call.
#[pyfunction]
#[pyo3(signature = (values, offsets, valid, tables, vocab, grid))]
fn scan_packed(
    py: Python<'_>,
    values: PyReadonlyArray1<u8>,
    offsets: PyReadonlyArray1<i64>,
    valid: Option<PyReadonlyArray1<bool>>,
    tables: &ScanTables,
    vocab: &ScanVocab,
    grid: &Bound<'_, PyArray2<u8>>,
) -> PyResult<()> {
    let vals = values.as_slice()?;
    let offs = offsets.as_slice()?;

    if offs.is_empty() {
        return Err(PyValueError::new_err("offsets must hold at least one entry"));
    }

    let n_rows = offs.len() - 1;
    let dims = grid.shape().to_vec();
    if dims.len() != 2 || dims[0] != vocab.tokens.len() || dims[1] != n_rows.div_ceil(8) {
        return Err(PyValueError::new_err(format!(
            "grid is {dims:?}, expected [{}, {}]",
            vocab.tokens.len(),
            n_rows.div_ceil(8)
        )));
    }
    // SAFETY: only the flags field of a live array object is read.
    if unsafe { (*grid.as_array_ptr()).flags } & numpy::npyffi::NPY_ARRAY_WRITEABLE == 0 {
        return Err(PyValueError::new_err("grid is read-only"));
    }

    let valid_slice: Option<&[bool]> = match &valid {
        Some(v) => {
            if v.len() != n_rows {
                return Err(PyValueError::new_err(format!(
                    "valid has {} entries, expected {n_rows}",
                    v.len()
                )));
            }
            Some(v.as_slice()?)
        }
        None => None,
    };

    // Validate offsets before entering the GIL-free scan.
    if offs[0] != 0 {
        return Err(PyValueError::new_err("offsets must be relative, starting at 0"));
    }
    for w in offs.windows(2) {
        if w[0] < 0 || w[1] < w[0] || w[1] as usize > vals.len() {
            return Err(PyValueError::new_err(
                "offsets are not ascending inside the value buffer",
            ));
        }
    }

    // SAFETY: the view covers exactly `grid`'s own elements (shape and
    // strides as NumPy reports them), and the caller guarantees exclusive
    // access to those bytes for the duration of the call (see above).
    let mut g = unsafe { grid.as_array_mut() };
    let t = tables.view();

    py.allow_threads(|| {
        for row in 0..n_rows {
            if let Some(v) = valid_slice {
                if !v[row] {
                    continue;
                }
            }

            let s = offs[row] as usize;
            let e = offs[row + 1] as usize;
            if s == e {
                continue;
            }

            let bytes = &vals[s..e];
            let (byte, bit) = (row >> 3, 0x80u8 >> (row & 7));
            walk_row(bytes, &t, |ts, te, h, low_len| {
                if let Some(code) = vocab.lookup(&bytes[ts..te], h, low_len, &t) {
                    g[[code as usize, byte]] |= bit;
                }
            });
        }
    });

    Ok(())
}

/// Return this tokenizer's lowered tokens for one string.
#[pyfunction]
fn tokens_of(py: Python<'_>, text: &[u8], tables: &ScanTables) -> Vec<Py<pyo3::types::PyBytes>> {
    let t = tables.view();
    let mut out = Vec::new();

    walk_row(text, &t, |ts, te, _h, _l| out.push((ts, te)));

    out.into_iter()
        .map(|(ts, te)| {
            // Rebuild the lowered bytes using the same table as the scanner.
            let mut buf = Vec::with_capacity(te - ts);
            lower_into(&text[ts..te], &t, &mut buf);
            pyo3::types::PyBytes::new(py, &buf).unbind()
        })
        .collect()
}
/// Return the extension version.
#[pyfunction]
fn version() -> &'static str {
    env!("CARGO_PKG_VERSION")
}

/// Lowercasing rules this build implements beyond the one-codepoint table.
/// `nativetok` refuses a build that lacks one it needs.
#[pyfunction]
fn features() -> Vec<&'static str> {
    vec!["dotted_capital_i_expands", "final_sigma_in_token", "packed_scan"]
}

/// Expose the scanner hash for testing.
#[pyfunction]
fn hash_of(b: &[u8]) -> u64 {
    hash_bytes(b)
}

#[pymodule]
fn nova_textscan(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<ScanTables>()?;
    m.add_class::<ScanVocab>()?;
    m.add_function(wrap_pyfunction!(scan_packed, m)?)?;
    m.add_function(wrap_pyfunction!(tokens_of, m)?)?;
    m.add_function(wrap_pyfunction!(version, m)?)?;
    m.add_function(wrap_pyfunction!(features, m)?)?;
    m.add_function(wrap_pyfunction!(hash_of, m)?)?;
    Ok(())
}