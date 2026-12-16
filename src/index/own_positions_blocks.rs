//! Own tests for the block path of a stacked merge on fields with positions.
//!
//! Strategy: the failure space is the shape of a posting list against the 128-entry block
//! edge and the read cap of the block path.  Tables cover (docs, term frequency) pairs
//! around the edges of one block, long docs above the read cap, and the mix of stacked and
//! deleting inputs.  Every case merges, then compares every word of every field with the
//! alive input docs: doc ids, term frequencies and positions.

use super::own_merge_support::{check, doc_of, merge, SegSpec};

/// `num_docs` docs, each `tf` times the word `w` and then `extra` filler words.
fn repeated(num_docs: usize, tf: usize, extra: usize, salt: usize) -> SegSpec {
    const FILLER: [&str; 4] = ["f0", "f1", "f2", "f3"];
    SegSpec::new(
        (0..num_docs)
            .map(|doc| {
                let mut words = vec!["w"; tf];
                for i in 0..extra {
                    words.push(FILLER[(doc + i + salt) % FILLER.len()]);
                }
                words.join(" ")
            })
            .collect(),
    )
}

/// The positions that end on, or one off, the 128-position block edge, and the doc counts
/// that end on, or one off, the 128-doc block edge.
#[test]
fn positions_at_block_edges() {
    // (docs, term frequency)
    let cases: [(usize, usize); 17] = [
        (1, 1),
        (1, 127),
        (1, 128),
        (1, 129),
        (1, 256),
        (127, 1),
        (128, 1),
        (129, 1),
        (64, 2),
        (65, 2),
        (43, 3),
        (2, 64),
        (2, 65),
        (3, 43),
        (130, 3),
        (256, 2),
        (300, 7),
    ];
    for (num_docs, tf) in cases {
        let specs = [
            repeated(num_docs, tf, 0, 0),
            repeated(num_docs, tf, 1, 1),
            repeated(1, tf, 0, 2),
        ];
        let merged = merge(&specs);
        assert!(
            merged.block_calls > 0,
            "({num_docs}, {tf}): the block path did not run"
        );
        assert!(check(&merged) > 0, "({num_docs}, {tf})");
    }
}

/// A doc with more than 128 positions, and docs above the 16,384-position read cap of the
/// block path, next to short docs in the same block.
#[test]
fn doc_with_more_than_128_positions() {
    let long = |n: usize, salt: usize| {
        doc_of(n, &["w", "w", "w", "x", "y"], move |i| i * 7 + salt)
    };
    let cases: [Vec<usize>; 5] = [
        vec![129],
        vec![300, 1, 2],
        vec![1, 128, 129, 1],
        vec![16_384, 3],
        vec![5, 16_385, 40_000, 2, 16_000],
    ];
    for lens in cases {
        let docs = |salt: usize| -> Vec<String> {
            lens.iter().map(|&n| long(n, salt)).collect()
        };
        let specs = [
            SegSpec::new(docs(0)),
            SegSpec::new(docs(1)),
            SegSpec::new(vec![long(3, 0)]),
        ];
        let merged = merge(&specs);
        assert!(merged.block_calls > 0, "{lens:?}");
        assert!(check(&merged) > 0, "{lens:?}");
    }
}

/// A stacked merge next to inputs with deletes: the inputs with deletes take the per-doc
/// path, and the output is the same.
#[test]
fn stacked_next_to_deletes() {
    // (docs per input, deleted local ids per input, the block path is expected)
    type Case = (&'static [usize], &'static [&'static [u32]], bool);
    let cases: [Case; 5] = [
        (&[200, 200, 200], &[&[], &[0, 5, 199], &[]], true),
        (&[130, 129, 3], &[&[], &[], &[1]], true),
        (&[128, 128], &[&[127], &[0]], false),
        (&[300, 300], &[&[], &[]], true),
        (&[3, 400, 3], &[&[0, 1, 2], &[], &[0, 1, 2]], true),
    ];
    for (sizes, deleted, expect_block) in cases {
        let specs: Vec<SegSpec> = sizes
            .iter()
            .zip(deleted)
            .enumerate()
            .map(|(k, (&n, deleted))| {
                repeated(n, 1 + k * 2, 2, k).with_deleted(deleted.to_vec())
            })
            .collect();
        let merged = merge(&specs);
        if expect_block {
            assert!(merged.block_calls > 0, "{sizes:?} {deleted:?}");
        } else {
            assert_eq!(merged.block_calls, 0, "{sizes:?} {deleted:?}");
        }
        assert!(check(&merged) > 0, "{sizes:?} {deleted:?}");
    }
}
