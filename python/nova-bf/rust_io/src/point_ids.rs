//! Generate point IDs for brute-force hits when the corpus has no ID column.
//!
//! Decode each hit's position into its file index and row, then hash
//! "{file_key}:{row}" with MD5 and format it as a lowercase UUID.
//! IDs must match `nova_bf.ids.make_point_id` and nova-load's `vf_point_id`
//! exactly to ensure search results use the same IDs as loaded points.
//!
//! Threads write fixed-length IDs into disjoint ranges of one output buffer.

use md5::{Digest, Md5};

/// Bytes per id: 32 hex digits and 4 dashes.
pub const ID_LEN: usize = 36;

/// Fewest hits worth giving a thread of their own.
const MIN_PER_THREAD: usize = 1 << 15;

const HEX: &[u8; 16] = b"0123456789abcdef";

/// Write the decimal digits of `v` to the end of `buf`, returning where they
/// start.
fn write_decimal(mut v: u64, buf: &mut [u8; 20]) -> usize {
    let mut i = buf.len();
    loop {
        i -= 1;
        buf[i] = b'0' + (v % 10) as u8;
        v /= 10;
        if v == 0 {
            return i;
        }
    }
}

/// Format a 16-byte digest as a 36-byte dashed lowercase-hex UUID.
fn format_uuid(digest: &[u8], out: &mut [u8]) {
    let mut o = 0;
    for (i, b) in digest.iter().enumerate() {
        if i == 4 || i == 6 || i == 8 || i == 10 {
            out[o] = b'-';
            o += 1;
        }
        out[o] = HEX[(b >> 4) as usize];
        out[o + 1] = HEX[(b & 0xf) as usize];
        o += 2;
    }
}

/// Check every encoded hit names a file in `keys`, so the hashing below
/// cannot fail part-way.
fn validate(n_keys: usize, enc: &[i64], max_rows: u64) -> Result<(), String> {
    if max_rows == 0 {
        return Err("max_rows must be positive".into());
    }
    for &e in enc {
        if e < 0 {
            return Err(format!("encoded hit {e} is negative"));
        }
        let file = e as u64 / max_rows;
        if file >= n_keys as u64 {
            return Err(format!("encoded hit {e} names file {file}, but only {n_keys} keys were given"));
        }
    }
    Ok(())
}

/// One thread's run: ids for `enc` into `out` (`enc.len() * ID_LEN` bytes).
/// `prefixes[f]` is file `f`'s key followed by `:`.
fn fill(prefixes: &[Vec<u8>], enc: &[i64], max_rows: u64, out: &mut [u8]) {
    let mut digits = [0u8; 20];
    for (e, dst) in enc.iter().zip(out.chunks_exact_mut(ID_LEN)) {
        let e = *e as u64;
        let mut h = Md5::new();
        h.update(&prefixes[(e / max_rows) as usize]);
        let start = write_decimal(e % max_rows, &mut digits);
        h.update(&digits[start..]);
        format_uuid(&h.finalize(), dst);
    }
}

/// Write the id of every encoded hit in `enc` into `out`, which must hold
/// exactly `enc.len() * ID_LEN` bytes. `threads == 0` means one per core.
/// Fails, writing nothing, when an encoded hit is negative or names a file
/// past the end of `keys`.
pub fn point_ids_into(
    keys: &[&[u8]],
    enc: &[i64],
    max_rows: u64,
    out: &mut [u8],
    threads: usize,
) -> Result<(), String> {
    if out.len() != enc.len() * ID_LEN {
        return Err(format!(
            "out holds {} bytes, {} ids need {}",
            out.len(),
            enc.len(),
            enc.len() * ID_LEN
        ));
    }
    validate(keys.len(), enc, max_rows)?;
    let prefixes: Vec<Vec<u8>> = keys
        .iter()
        .map(|k| {
            let mut p = Vec::with_capacity(k.len() + 1);
            p.extend_from_slice(k);
            p.push(b':');
            p
        })
        .collect();
    let threads = if threads == 0 {
        std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1)
    } else {
        threads
    };
    let threads = threads.min(enc.len().div_ceil(MIN_PER_THREAD)).max(1);
    if threads == 1 {
        fill(&prefixes, enc, max_rows, out);
        return Ok(());
    }
    let per = enc.len().div_ceil(threads);
    std::thread::scope(|s| {
        for (e, o) in enc.chunks(per).zip(out.chunks_mut(per * ID_LEN)) {
            let prefixes = &prefixes;
            s.spawn(move || fill(prefixes, e, max_rows, o));
        }
    });
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ids(keys: &[&str], enc: &[i64], max_rows: u64, threads: usize) -> Vec<String> {
        let keys: Vec<&[u8]> = keys.iter().map(|k| k.as_bytes()).collect();
        let mut out = vec![0u8; enc.len() * ID_LEN];
        point_ids_into(&keys, enc, max_rows, &mut out, threads).unwrap();
        out.chunks(ID_LEN).map(|c| String::from_utf8(c.to_vec()).unwrap()).collect()
    }

    /// Straightforward reference: md5 of the formatted string.
    fn reference(key: &str, row: u64) -> String {
        let h = Md5::digest(format!("{key}:{row}").as_bytes());
        let hex: String = h.iter().map(|b| format!("{b:02x}")).collect();
        format!("{}-{}-{}-{}-{}", &hex[..8], &hex[8..12], &hex[12..16], &hex[16..20], &hex[20..])
    }

    #[test]
    fn known_value() {
        // nova_bf.ids.make_point_id("a.parquet", 0)
        let got = ids(&["a.parquet"], &[0], 100, 1);
        assert_eq!(got, vec!["c31cd584-d16e-b662-d5b2-b29383412417".to_string()]);
    }

    #[test]
    fn matches_reference_across_threads() {
        let keys = ["s3://b/x/part-0.parquet", "dir/ü€😀:odd.parquet", ""];
        let max_rows = 100_000_000u64;
        let enc: Vec<i64> = (0..200_000u64)
            .map(|i| ((i % 3) * max_rows + (i * 7919) % max_rows) as i64)
            .chain([0, (max_rows - 1) as i64, (2 * max_rows + max_rows - 1) as i64])
            .collect();
        let want: Vec<String> = enc
            .iter()
            .map(|&e| reference(keys[(e as u64 / max_rows) as usize], e as u64 % max_rows))
            .collect();
        for t in [1, 3, 0] {
            assert_eq!(ids(&keys, &enc, max_rows, t), want);
        }
    }

    #[test]
    fn empty() {
        assert!(ids(&[], &[], 10, 0).is_empty());
    }

    #[test]
    fn rejects_bad_hits() {
        let mut out = vec![0u8; ID_LEN];
        assert!(point_ids_into(&[b"a"], &[-1], 10, &mut out, 1).is_err());
        assert!(point_ids_into(&[b"a"], &[10], 10, &mut out, 1).is_err());
        assert!(point_ids_into(&[b"a"], &[0], 0, &mut out, 1).is_err());
        assert!(point_ids_into(&[b"a"], &[0, 1], 10, &mut out, 1).is_err());
    }
}
