//! Own tests for the whole-block doc id remap of a stacked merge (fields without positions).
//!
//! Strategy: the input space is (segment sizes) x (which segments have deletes).  A table
//! over that space replaces one-off examples.  Each case merges, then checks every word of
//! every field against the alive input docs, so a wrong id offset of any input shows up as a
//! wrong doc id of a word.  The delete cases also check which path ran.

use super::own_merge_support::{check, doc_of, merge, SegSpec};

const VOCAB: [&str; 5] = ["alpha", "beta", "gamma", "delta", "common"];

/// `n` docs; each has the word `common` and a word that is unique to it.
fn segment(n: usize, first_id: usize) -> SegSpec {
    SegSpec::new(
        (0..n)
            .map(|i| {
                format!(
                    "common u{} {}",
                    first_id + i,
                    doc_of(3, &VOCAB, |k| (first_id + i) * 3 + k)
                )
            })
            .collect(),
    )
}

fn stacked(sizes: &[usize]) -> Vec<SegSpec> {
    let mut first_id = 0;
    sizes
        .iter()
        .map(|&n| {
            let spec = segment(n, first_id);
            first_id += n;
            spec
        })
        .collect()
}

/// The id offset of each input: the doc ids of every word of every input follow the inputs
/// in order, with offsets 0, n0, n0 + n1, ...
#[test]
fn stacked_offsets() {
    let cases: [&[usize]; 7] = [
        &[1],
        &[128, 128],
        &[130, 1, 257],
        &[1, 1, 1, 1],
        &[127, 129, 255, 1],
        &[300, 300],
        &[2, 600, 3],
    ];
    for sizes in cases {
        let specs = stacked(sizes);
        let merged = merge(&specs);
        assert!(
            merged.block_calls > 0,
            "{sizes:?}: the block path did not run"
        );
        assert!(check(&merged) > 0);
        // The offset of each input, stated directly: input k's unique word `u<id>` is in
        // exactly one merged doc, `id`.
        let reader = merged.index.reader().unwrap();
        let searcher = reader.searcher();
        let segment_reader = &searcher.segment_readers()[0];
        let basic = segment_reader.inverted_index(merged.fields.basic).unwrap();
        let mut base = 0u32;
        for &n in sizes {
            for local in 0..n as u32 {
                let term = crate::Term::from_field_text(
                    merged.fields.basic,
                    &format!("u{}", base + local),
                );
                let mut postings = basic
                    .read_postings(&term, crate::schema::IndexRecordOption::Basic)
                    .unwrap()
                    .unwrap();
                use crate::DocSet;
                assert_eq!(postings.doc(), base + local, "sizes {sizes:?}");
                assert_eq!(postings.advance(), crate::TERMINATED);
            }
            base += n as u32;
        }
    }
}

/// A merge with deletes in every input takes the per-doc path only; with deletes in some
/// inputs, the other inputs may still take the block path; output is right in each case.
#[test]
fn deletes_keep_the_per_doc_path() {
    // (sizes, deleted local ids of each input; empty: no deletes)
    type Case = (&'static [usize], &'static [&'static [u32]], bool);
    let cases: [Case; 6] = [
        (&[200, 200], &[&[0], &[5, 7]], false),
        (&[130, 257], &[&[1, 2, 3], &[0]], false),
        (&[128, 128, 128], &[&[127], &[0], &[64]], false),
        (&[200, 200, 200], &[&[], &[3, 4], &[]], true),
        (&[200, 200, 200], &[&[9], &[], &[]], true),
        (&[129, 300, 2], &[&[], &[], &[1]], true),
    ];
    for (sizes, deleted, expect_block) in cases {
        let specs: Vec<SegSpec> = stacked(sizes)
            .into_iter()
            .zip(deleted)
            .map(|(spec, deleted)| spec.with_deleted(deleted.to_vec()))
            .collect();
        let merged = merge(&specs);
        if expect_block {
            assert!(merged.block_calls > 0, "{sizes:?} {deleted:?}");
        } else {
            assert_eq!(merged.block_calls, 0, "{sizes:?} {deleted:?}");
        }
        assert!(check(&merged) > 0);
    }
}
