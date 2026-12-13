//! Remap a decoded sparse file's CSR arrays into a query vocabulary in one
//! pass: look every token id up in an id-indexed table, drop the entries the
//! table maps to a negative position, and pack the rest in place order.
//!
//! The outputs are sized to the entries kept, not to the input: a cheap
//! first pass (`count_kept`) counts them so the caller can allocate exactly
//! that much before the remap writes.
//!
//! The same pass reports what the caller otherwise scans the arrays for
//! again: whether every input value is finite, whether the kept columns are
//! strictly increasing inside every row (so the output is a valid CSR with
//! unique columns and needs no coalescing), and the smallest and largest
//! kept value.
//!
//! The table the caller passes has one 4-byte entry per vocabulary id, which
//! is larger than a core's private cache, and both passes look up every
//! entry of the file in it. When the table numbers its kept ids in id order
//! (the query vocabulary is sorted, so it does), it is first condensed into a
//! `RankTable` of about one bit per id, small enough to stay cache-resident:
//! a kept id's column is then the number of kept ids below it. A table that
//! does not number its ids that way takes the direct lookup instead; both
//! give the same result.

/// What one remap pass found.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RemapResult {
    /// Entries kept (written to the outputs).
    pub nnz: u64,
    /// Kept columns strictly increase within every row.
    pub sorted_unique: bool,
    /// Every INPUT value (kept or dropped) is finite.
    pub finite: bool,
    /// Smallest and largest kept value (+inf / -inf when nothing is kept).
    pub vmin: f32,
    pub vmax: f32,
}

/// A lookup table whose kept ids are numbered 0, 1, 2, ... in id order,
/// condensed to one word per 32 ids: the low 32 bits say which of those ids
/// are kept, the high 32 bits how many ids below the first of them are. A
/// kept id's column is that count plus the kept ids before it in its word.
struct RankTable {
    words: Vec<u64>,
    /// The last id of the table: a larger id is looked up as this one.
    last: usize,
}

impl RankTable {
    /// The condensed form of `lut` (not empty), or None when its kept ids
    /// are not numbered in id order.
    fn build(lut: &[i32]) -> Option<RankTable> {
        let mut words = Vec::with_capacity(lut.len().div_ceil(32));
        // Column numbers are i32, so the count of kept ids stays in u32.
        let mut rank: u32 = 0;
        for chunk in lut.chunks(32) {
            let (base, mut bits) = (rank, 0u32);
            for (j, &t) in chunk.iter().enumerate() {
                if t >= 0 {
                    if t as u32 != rank {
                        return None;
                    }
                    bits |= 1 << j;
                    rank += 1;
                }
            }
            words.push(((base as u64) << 32) | bits as u64);
        }
        Some(RankTable { words, last: lut.len() - 1 })
    }

    /// `(keep, column)` of token `id`: keep is 1 when the table keeps it (the
    /// column is then its column) and 0 when it drops it (the column is
    /// then meaningless).
    #[inline(always)]
    fn lookup(&self, id: u32) -> (u32, i32) {
        let c = (id as usize).min(self.last);
        // SAFETY: c <= last, and `words` holds a word for every 32 ids up to it.
        let e = unsafe { *self.words.get_unchecked(c >> 5) };
        let (sh, bits) = ((c & 31) as u32, e as u32);
        let below = (bits & ((1u32 << sh) - 1)).count_ones();
        ((bits >> sh) & 1, ((e >> 32) as u32 + below) as i32)
    }

    #[inline(always)]
    fn keeps(&self, id: u32) -> u64 {
        let c = (id as usize).min(self.last);
        // SAFETY: as in `lookup`.
        let e = unsafe { *self.words.get_unchecked(c >> 5) };
        (e >> (c & 31)) & 1
    }
}

/// How many entries `remap_csr` keeps with this `lut`: the entries whose
/// token id the table maps to a non-negative column (an id past the table
/// takes the table's last entry, as in `remap_csr`). Validates nothing
/// else; `remap_csr` does.
pub fn count_kept(indices: &[u32], lut: &[i32]) -> Result<u64, String> {
    if lut.is_empty() {
        return Err("empty lookup table".into());
    }
    Ok(match RankTable::build(lut) {
        Some(t) => sum4(indices, |id| t.keeps(id)),
        None => {
            let last = lut.len() - 1;
            sum4(indices, |id| (lut[(id as usize).min(last)] >= 0) as u64)
        }
    })
}

/// Sum of `keep(id)` over `indices`, in four independent sums so the table
/// lookups overlap.
#[inline(always)]
fn sum4(indices: &[u32], keep: impl Fn(u32) -> u64) -> u64 {
    let mut c = [0u64; 4];
    let chunks = indices.chunks_exact(4);
    let tail = chunks.remainder();
    for q in chunks {
        for j in 0..4 {
            c[j] += keep(q[j]);
        }
    }
    c.iter().sum::<u64>() + tail.iter().map(|&id| keep(id)).sum::<u64>()
}

/// `indptr` (rows + 1 offsets, starting at 0 and ending at `indices.len()`),
/// `indices` and `values` are the input CSR; `lut[id]` is the output column
/// of token `id` or negative to drop it, and an id past the table takes the
/// table's last entry. `signed_ids` says the ids were stored signed: one
/// with its top bit set is negative and is refused.
///
/// `out_indptr` gets rows + 1 offsets; `out_indices` / `out_values` must
/// hold at least the entries kept (`count_kept`). The first `nnz` entries
/// are the result; entries past them may be overwritten (scratch), nothing
/// past the outputs' ends is. Outputs too small for the kept entries are
/// refused (the outputs are then unspecified), never written past.
pub fn remap_csr(
    indptr: &[i64],
    indices: &[u32],
    values: &[f32],
    lut: &[i32],
    signed_ids: bool,
    out_indptr: &mut [i64],
    out_indices: &mut [i32],
    out_values: &mut [f32],
) -> Result<RemapResult, String> {
    let nnz_in = indices.len();
    if values.len() != nnz_in {
        return Err(format!("{} indices but {} values", nnz_in, values.len()));
    }
    if indptr.is_empty() || out_indptr.len() != indptr.len() {
        return Err("indptr and out_indptr must hold rows + 1 offsets".into());
    }
    if lut.is_empty() {
        return Err("empty lookup table".into());
    }
    if indptr[0] != 0 || indptr[indptr.len() - 1] != nnz_in as i64 {
        return Err("indptr does not span the arrays".into());
    }
    match RankTable::build(lut) {
        Some(t) => remap_rank(indptr, indices, values, &t, signed_ids, out_indptr,
                              out_indices, out_values),
        None => remap_lut(indptr, indices, values, lut, signed_ids, out_indptr,
                          out_indices, out_values),
    }
}

/// `remap_csr` through the table itself, one entry at a time (arguments
/// already checked as `remap_csr` checks them).
#[allow(clippy::too_many_arguments)]
fn remap_lut(
    indptr: &[i64],
    indices: &[u32],
    values: &[f32],
    lut: &[i32],
    signed_ids: bool,
    out_indptr: &mut [i64],
    out_indices: &mut [i32],
    out_values: &mut [f32],
) -> Result<RemapResult, String> {
    let nnz_in = indices.len();
    let cap = out_indices.len().min(out_values.len());
    let last = lut.len() - 1;
    let n_rows = indptr.len() - 1;
    let mut w = 0usize;
    let mut sorted = true;
    let mut nonfinite = false;
    let mut negative = false;
    let (mut vmin, mut vmax) = (f32::INFINITY, f32::NEG_INFINITY);
    for r in 0..n_rows {
        let (a, b) = (indptr[r], indptr[r + 1]);
        if a < 0 || b < a || b as usize > nnz_in {
            return Err(format!("indptr is not monotone at row {r}"));
        }
        out_indptr[r] = w as i64;
        let (a, b) = (a as usize, b as usize);
        let mut prev: i32 = -1;
        for k in a..b {
            let id = indices[k];
            let v = values[k];
            nonfinite |= !v.is_finite();
            negative |= signed_ids && (id >> 31) != 0;
            let t = lut[(id as usize).min(last)];
            if t >= 0 {
                if w >= cap {
                    return Err("outputs are too small for the kept entries".into());
                }
                out_indices[w] = t;
                out_values[w] = v;
                sorted &= t > prev;
                prev = t;
                if v < vmin {
                    vmin = v;
                }
                if v > vmax {
                    vmax = v;
                }
                w += 1;
            }
        }
    }
    out_indptr[n_rows] = w as i64;
    if negative {
        return Err("negative token id".into());
    }
    Ok(RemapResult { nnz: w as u64, sorted_unique: sorted, finite: !nonfinite, vmin, vmax })
}

/// `remap_csr` through a `RankTable`, with the faster population count when
/// the CPU has one (the crate is built for the baseline x86-64, which lacks
/// it).
#[allow(clippy::too_many_arguments)]
fn remap_rank(
    indptr: &[i64],
    indices: &[u32],
    values: &[f32],
    t: &RankTable,
    signed_ids: bool,
    out_indptr: &mut [i64],
    out_indices: &mut [i32],
    out_values: &mut [f32],
) -> Result<RemapResult, String> {
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("popcnt") {
            // SAFETY: the CPU has the instruction the function is built with.
            return unsafe {
                remap_rank_popcnt(indptr, indices, values, t, signed_ids, out_indptr,
                                  out_indices, out_values)
            };
        }
    }
    remap_rank_body(indptr, indices, values, t, signed_ids, out_indptr, out_indices, out_values)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "popcnt")]
#[allow(clippy::too_many_arguments)]
unsafe fn remap_rank_popcnt(
    indptr: &[i64],
    indices: &[u32],
    values: &[f32],
    t: &RankTable,
    signed_ids: bool,
    out_indptr: &mut [i64],
    out_indices: &mut [i32],
    out_values: &mut [f32],
) -> Result<RemapResult, String> {
    remap_rank_body(indptr, indices, values, t, signed_ids, out_indptr, out_indices, out_values)
}

/// The remap itself. Each row is packed first, with nothing but the lookup
/// in the loop: every entry is written at the next free output slot and the
/// slot advances only when the entry is kept, so a dropped entry costs no
/// branch (its write is overwritten by the next one, or lies past the
/// result). The row's checks then run over its input and its packed output
/// while both are still in cache: the finite and sign tests, the order of
/// the kept columns and the extreme values.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn remap_rank_body(
    indptr: &[i64],
    indices: &[u32],
    values: &[f32],
    t: &RankTable,
    signed_ids: bool,
    out_indptr: &mut [i64],
    out_indices: &mut [i32],
    out_values: &mut [f32],
) -> Result<RemapResult, String> {
    let nnz_in = indices.len();
    let cap = out_indices.len().min(out_values.len());
    let n_rows = indptr.len() - 1;
    let sign_bit = if signed_ids { 1u32 << 31 } else { 0 };
    let mut w = 0usize;
    let mut unsorted = false;
    let mut nonfinite = false;
    let mut negative = false;
    let mut ext = Extremes::new();
    for r in 0..n_rows {
        let (a, b) = (indptr[r], indptr[r + 1]);
        if a < 0 || b < a || b as usize > nnz_in {
            return Err(format!("indptr is not monotone at row {r}"));
        }
        out_indptr[r] = w as i64;
        let (ids, vals) = (&indices[a as usize..b as usize], &values[a as usize..b as usize]);
        let w0 = w;
        if cap - w >= ids.len() {
            // Room for the whole row, so no write below reaches `cap`.
            for (&id, &v) in ids.iter().zip(vals) {
                let (keep, col) = t.lookup(id);
                // SAFETY: w <= w0 + (entries so far) < w0 + ids.len() <= cap,
                // and cap is no larger than either output.
                unsafe {
                    *out_indices.get_unchecked_mut(w) = col;
                    *out_values.get_unchecked_mut(w) = v;
                }
                w += keep as usize;
            }
        } else {
            // The row may not fit: write only kept entries, refusing the
            // first that has no room.
            for (&id, &v) in ids.iter().zip(vals) {
                let (keep, col) = t.lookup(id);
                if keep != 0 {
                    if w >= cap {
                        return Err("outputs are too small for the kept entries".into());
                    }
                    out_indices[w] = col;
                    out_values[w] = v;
                    w += 1;
                }
            }
        }
        // Branch-free folds, so the compiler can vectorise them.
        let mut bad = 0u32;
        for &v in vals {
            bad |= ((v.to_bits() & 0x7f80_0000) == 0x7f80_0000) as u32;
        }
        nonfinite |= bad != 0;
        let mut top = 0u32;
        for &id in ids {
            top |= id;
        }
        negative |= top & sign_bit != 0;
        // Kept columns are never negative, so the first kept column of a
        // row needs no test.
        let mut out_of_order = 0u32;
        for p in out_indices[w0..w].windows(2) {
            out_of_order |= (p[0] >= p[1]) as u32;
        }
        unsorted |= out_of_order != 0;
        ext.add(&out_values[w0..w]);
    }
    out_indptr[n_rows] = w as i64;
    if negative {
        return Err("negative token id".into());
    }
    let (vmin, vmax) = ext.finish();
    Ok(RemapResult { nnz: w as u64, sorted_unique: !unsorted, finite: !nonfinite, vmin, vmax })
}

/// The smallest and largest of the kept values, equal to what one pass
/// keeping `if v < min { min = v }` and `if v > max { max = v }` gives, but
/// folded four values at a time.
///
/// Only two things can tell those results apart: a NaN, which neither keeps
/// (a NaN compares false both ways, here as there), and the sign of a zero:
/// the one pass keeps the FIRST value equal to the extreme, and +0 and -0
/// compare equal. Any two other equal values are the same bits, so the
/// order they are met in does not matter. So the first kept zero is noted,
/// and a zero extreme takes its sign.
struct Extremes {
    lo: [f32; 4],
    hi: [f32; 4],
    first_zero: Option<f32>,
}

impl Extremes {
    fn new() -> Self {
        Extremes { lo: [f32::INFINITY; 4], hi: [f32::NEG_INFINITY; 4], first_zero: None }
    }

    /// Fold in the next kept values, in their order.
    #[inline(always)]
    fn add(&mut self, vals: &[f32]) {
        let quads = vals.chunks_exact(4);
        let tail = quads.remainder();
        let mut zero = false;
        #[cfg(target_arch = "x86_64")]
        {
            use std::arch::x86_64::*;
            // SAFETY: SSE is part of every x86-64 CPU; the loads read four
            // floats of `q`, which holds four.
            unsafe {
                let (mut lo, mut hi) = (_mm_loadu_ps(self.lo.as_ptr()), _mm_loadu_ps(self.hi.as_ptr()));
                let mut z = _mm_setzero_ps();
                for q in quads {
                    let x = _mm_loadu_ps(q.as_ptr());
                    // minps(x, lo) is `x < lo ? x : lo` per lane, maxps alike.
                    lo = _mm_min_ps(x, lo);
                    hi = _mm_max_ps(x, hi);
                    z = _mm_or_ps(z, _mm_cmpeq_ps(x, _mm_setzero_ps()));
                }
                _mm_storeu_ps(self.lo.as_mut_ptr(), lo);
                _mm_storeu_ps(self.hi.as_mut_ptr(), hi);
                zero |= _mm_movemask_ps(z) != 0;
            }
        }
        #[cfg(not(target_arch = "x86_64"))]
        for q in quads {
            for j in 0..4 {
                self.lo[j] = if q[j] < self.lo[j] { q[j] } else { self.lo[j] };
                self.hi[j] = if q[j] > self.hi[j] { q[j] } else { self.hi[j] };
                zero |= q[j] == 0.0;
            }
        }
        for &v in tail {
            self.lo[0] = if v < self.lo[0] { v } else { self.lo[0] };
            self.hi[0] = if v > self.hi[0] { v } else { self.hi[0] };
            zero |= v == 0.0;
        }
        if zero && self.first_zero.is_none() {
            self.first_zero = vals.iter().copied().find(|&v| v == 0.0);
        }
    }

    fn finish(self) -> (f32, f32) {
        let (mut vmin, mut vmax) = (f32::INFINITY, f32::NEG_INFINITY);
        for j in 0..4 {
            vmin = if self.lo[j] < vmin { self.lo[j] } else { vmin };
            vmax = if self.hi[j] > vmax { self.hi[j] } else { vmax };
        }
        if let Some(z) = self.first_zero {
            if vmin == 0.0 {
                vmin = z;
            }
            if vmax == 0.0 {
                vmax = z;
            }
        }
        (vmin, vmax)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Remap into outputs of exactly the counted size.
    fn run(indptr: &[i64], idx: &[u32], val: &[f32], lut: &[i32], signed: bool)
        -> Result<(RemapResult, Vec<i64>, Vec<i32>, Vec<f32>), String> {
        let kept = count_kept(idx, lut)? as usize;
        let mut op = vec![0i64; indptr.len()];
        let mut oi = vec![0i32; kept];
        let mut ov = vec![0f32; kept];
        let r = remap_csr(indptr, idx, val, lut, signed, &mut op, &mut oi, &mut ov)?;
        assert_eq!(r.nnz as usize, kept);
        Ok((r, op, oi, ov))
    }

    #[test]
    fn counts_what_the_remap_keeps() {
        let lut = [-1, 0, -1, 1, 2, -1];
        for n in 0..12u32 {
            let idx: Vec<u32> = (0..n).map(|i| (i * 7 + 1) % 9).collect();
            let want = idx.iter().filter(|&&i| lut[(i as usize).min(5)] >= 0).count();
            assert_eq!(count_kept(&idx, &lut).unwrap() as usize, want);
        }
        assert_eq!(count_kept(&[4_000_000_000, 0], &[-1, 0]).unwrap(), 1);
        assert!(count_kept(&[0], &[]).is_err());
    }

    #[test]
    fn outputs_too_small_are_refused() {
        let lut = [0, 1, 2, -1];
        let (ip, idx, val) = ([0i64, 3], [0u32, 1, 3], [1.0f32, 2.0, 3.0]);
        let mut op = vec![0i64; 2];
        for (ni, nv) in [(1usize, 2usize), (2, 1), (0, 0)] {
            let mut oi = vec![0i32; ni];
            let mut ov = vec![0f32; nv];
            assert!(remap_csr(&ip, &idx, &val, &lut, false, &mut op, &mut oi, &mut ov).is_err());
        }
        // exactly the kept entries suffice, and larger outputs work too;
        // nothing past the outputs' ends is written (entries past `nnz`
        // inside them are scratch)
        for extra in [0usize, 3] {
            let mut oi = vec![-7i32; 2 + extra + 4];
            let mut ov = vec![-7f32; 2 + extra + 4];
            let r = remap_csr(&ip, &idx, &val, &lut, false, &mut op,
                              &mut oi[..2 + extra], &mut ov[..2 + extra]).unwrap();
            assert_eq!((r.nnz, &oi[..2], &ov[..2]), (2, &[0, 1][..], &[1.0, 2.0][..]));
            assert!(oi[2 + extra..].iter().all(|&x| x == -7));
            assert!(ov[2 + extra..].iter().all(|&x| x == -7.0));
        }
    }

    /// A small deterministic generator (xorshift), so the tests need no crate.
    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }
        fn below(&mut self, n: u64) -> u64 {
            self.next() % n.max(1)
        }
    }

    /// A rank-ordered lut over `n` ids keeping about `keep_pct` percent of
    /// them (the last entry dropped, as the caller builds it, unless
    /// `keep_last`).
    fn rank_lut(rng: &mut Rng, n: usize, keep_pct: u64, keep_last: bool) -> Vec<i32> {
        let mut c = 0;
        (0..n).map(|i| {
            let keep = if i + 1 == n { keep_last } else { rng.below(100) < keep_pct };
            if keep { c += 1; c - 1 } else { -1 - rng.below(3) as i32 }
        }).collect()
    }

    /// Both remaps (and both builds of the condensed one), for the same
    /// arguments: results, errors, row offsets and the kept entries must
    /// match bit for bit.
    fn same_as_lut(indptr: &[i64], idx: &[u32], val: &[f32], lut: &[i32], signed: bool,
                   cap: usize) {
        let want_count = {
            let last = lut.len() - 1;
            idx.iter().filter(|&&i| lut[(i as usize).min(last)] >= 0).count() as u64
        };
        assert_eq!(count_kept(idx, lut).unwrap(), want_count);
        let n_op = indptr.len();
        let run = |which: u8| {
            let mut op = vec![-9i64; n_op];
            let mut oi = vec![-9i32; cap];
            let mut ov = vec![-9f32; cap];
            let r = match which {
                0 => remap_lut(indptr, idx, val, lut, signed, &mut op, &mut oi, &mut ov),
                1 => remap_csr(indptr, idx, val, lut, signed, &mut op, &mut oi, &mut ov),
                _ => match RankTable::build(lut) {
                    Some(t) => remap_rank_body(indptr, idx, val, &t, signed, &mut op,
                                               &mut oi, &mut ov),
                    None => remap_lut(indptr, idx, val, lut, signed, &mut op, &mut oi, &mut ov),
                },
            };
            r.map(|r| {
                let n = r.nnz as usize;
                let bits: Vec<u32> = ov[..n].iter().map(|v| v.to_bits()).collect();
                ((r.nnz, r.sorted_unique, r.finite, r.vmin.to_bits(), r.vmax.to_bits()),
                 op, oi[..n].to_vec(), bits)
            })
        };
        let want = run(0);
        assert_eq!(run(1), want);
        assert_eq!(run(2), want);
    }

    #[test]
    fn condensed_table_matches_the_direct_lookup() {
        let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
        let specials = [0.0f32, -0.0, f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 1.0, -1.0,
                        f32::MIN_POSITIVE, 5.0];
        for case in 0..3000 {
            let n_lut = 1 + rng.below(if case % 50 == 0 { 70_000 } else { 300 }) as usize;
            let (pct, keep_last) = (rng.below(101), rng.below(4) == 0);
            let lut = rank_lut(&mut rng, n_lut, pct, keep_last);
            let n_rows = rng.below(12) as usize;
            let mut indptr = vec![0i64];
            let (mut idx, mut val) = (vec![], vec![]);
            let sorted_rows = rng.below(2) == 0;
            for _ in 0..n_rows {
                let len = rng.below(40) as usize;
                let mut row: Vec<u32> = (0..len).map(|_| match rng.below(20) {
                    0 => u32::MAX - rng.below(4) as u32,          // negative when signed
                    1 => (n_lut + rng.below(5) as usize) as u32,  // past the table
                    _ => rng.below(n_lut as u64) as u32,
                }).collect();
                if sorted_rows {
                    row.sort_unstable();
                    row.dedup();
                }
                for &id in &row {
                    idx.push(id);
                    val.push(match rng.below(6) {
                        0 => specials[rng.below(specials.len() as u64) as usize],
                        1 => rng.below(4) as f32 - 2.0,
                        _ => (rng.below(1 << 20) as f32 - 4.0e5) / 1.0e3,
                    });
                }
                indptr.push(idx.len() as i64);
            }
            let kept = count_kept(&idx, &lut).unwrap() as usize;
            let signed = rng.below(2) == 0;
            // exact outputs, larger ones, and too small ones
            let cap = match rng.below(4) {
                0 => kept.saturating_sub(1 + rng.below(3) as usize),
                1 => kept + rng.below(8) as usize,
                _ => kept,
            };
            same_as_lut(&indptr, &idx, &val, &lut, signed, cap);
            if case % 7 == 0 && n_rows > 0 {
                // a broken row offset
                let mut bad = indptr.clone();
                let r = 1 + rng.below(n_rows as u64) as usize;
                bad[r] = if rng.below(2) == 0 { -1 } else { bad[r - 1] - 1 };
                if r == n_rows { bad.push(idx.len() as i64); }
                same_as_lut(&bad, &idx, &val, &lut, signed, kept);
            }
        }
    }

    #[test]
    fn a_table_out_of_id_order_takes_the_direct_lookup() {
        // columns not numbered in id order, and a repeated column
        for lut in [vec![1, -1, 0, -1], vec![0, 0, -1], vec![-1, 1, 2, -1]] {
            assert!(RankTable::build(&lut).is_none());
            let idx = [2u32, 0, 1, 3, 9, 2];
            let val = [1.0f32, 2.0, 3.0, 4.0, 5.0, -0.0];
            for cap in [0usize, 2, 3, 6] {
                same_as_lut(&[0, 3, 6], &idx, &val, &lut, false, cap);
            }
        }
        assert!(RankTable::build(&[0, -1, 1, 2, -5]).is_some());
    }

    #[test]
    fn zero_signs_follow_the_first_kept_zero() {
        let lut: Vec<i32> = (0..64).collect();
        for vals in [[0.0f32, -0.0, 0.0, -0.0, 0.0, 0.0], [-0.0, 0.0, -0.0, 0.0, 0.0, 0.0],
                     [1.0, 2.0, 3.0, 4.0, -0.0, 0.0], [-1.0, 0.0, -0.0, 1.0, 0.0, 0.0],
                     [f32::NAN, -0.0, 0.0, f32::NAN, 0.0, -0.0]] {
            // one row and one row per value, so the zeros land in the
            // four-wide fold and in its tail
            same_as_lut(&[0, 6], &[0, 1, 2, 3, 4, 5], &vals, &lut, false, 6);
            same_as_lut(&[0, 1, 2, 3, 4, 5, 6], &[0, 1, 2, 3, 4, 5], &vals, &lut, false, 6);
            same_as_lut(&[0, 4, 6], &[0, 1, 2, 3, 0, 5], &vals, &lut, false, 6);
        }
    }

    #[test]
    fn a_query_vocabulary_past_u16() {
        // more than 65536 kept columns, so columns above u16 are exercised
        let n = 200_000usize;
        let lut: Vec<i32> = (0..n).map(|i| if i % 3 == 0 { (i / 3) as i32 } else { -1 }).collect();
        let idx: Vec<u32> = (0..n as u32).step_by(7).chain([u32::MAX, n as u32 + 5]).collect();
        let val: Vec<f32> = (0..idx.len()).map(|i| i as f32 * 0.5 - 100.0).collect();
        let indptr = [0i64, 10, 1000, idx.len() as i64];
        same_as_lut(&indptr, &idx, &val, &lut, false, idx.len());
        let (r, _, oi, _) = run(&indptr, &idx, &val, &lut, false).unwrap();
        assert!(r.sorted_unique && *oi.iter().max().unwrap() > 65_535);
    }

    #[test]
    fn drops_and_packs() {
        // lut: ids 1 -> 0, 3 -> 1, 4 -> 2; everything else dropped
        let lut = [-1, 0, -1, 1, 2, -1];
        let (r, op, oi, ov) = run(&[0, 3, 3, 6], &[0, 1, 4, 3, 9, 4_000_000_000],
                                  &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &lut, false).unwrap();
        assert_eq!(op, vec![0, 2, 2, 3]);
        assert_eq!(oi, vec![0, 2, 1]);
        assert_eq!(ov, vec![2.0, 3.0, 4.0]);
        assert!(r.sorted_unique && r.finite);
        assert_eq!((r.vmin, r.vmax), (2.0, 4.0));
    }

    #[test]
    fn flags_unsorted_duplicates_and_nonfinite() {
        let lut = [0, 1, 2, -1];
        let (r, ..) = run(&[0, 2], &[1, 0], &[1.0, 1.0], &lut, false).unwrap();
        assert!(!r.sorted_unique);
        let (r, ..) = run(&[0, 2], &[1, 1], &[1.0, 1.0], &lut, false).unwrap();
        assert!(!r.sorted_unique);
        // order across a row boundary is free
        let (r, ..) = run(&[0, 1, 2], &[2, 0], &[1.0, 1.0], &lut, false).unwrap();
        assert!(r.sorted_unique);
        // a non-finite value counts even on a dropped token
        let (r, ..) = run(&[0, 2], &[0, 9], &[1.0, f32::NAN], &lut, false).unwrap();
        assert!(!r.finite && r.nnz == 1);
        let (r, ..) = run(&[0, 1], &[0], &[f32::INFINITY], &lut, false).unwrap();
        assert!(!r.finite);
    }

    #[test]
    fn empty_and_refused() {
        let lut = [0, -1];
        let (r, op, ..) = run(&[0, 0, 0], &[], &[], &lut, false).unwrap();
        assert_eq!((r.nnz, op), (0, vec![0, 0, 0]));
        assert!(r.sorted_unique && r.finite && r.vmin == f32::INFINITY);
        assert!(run(&[0, 1], &[0x8000_0000], &[1.0], &lut, true).is_err());
        assert!(run(&[0, 1], &[0x8000_0000], &[1.0], &lut, false).is_ok());
        assert!(run(&[1, 1], &[0], &[1.0], &lut, false).is_err());
        assert!(run(&[0, 2], &[0], &[1.0], &lut, false).is_err());
        assert!(run(&[0, 1], &[0], &[1.0], &[], false).is_err());
    }
}
