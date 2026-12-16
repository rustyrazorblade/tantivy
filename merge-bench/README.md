# Segment merge harness

A shared harness to judge a change to the segment merge: an equivalence test, a merge bench and
a query bench, with an A/B driver.  The workload is many small in-memory segments merged into
one.

Two harness branches hold the same files:

- `merge-bench-harness`: on `main`.  Build a patch here for an upstream PR.
- `merge-bench-harness-0.27`: on tag `0.27.0`.  Copy the patch here to check it on 0.27.

Build each patch branch on top of a harness branch, so the base of the A/B is the harness
branch head and the patch is your branch head.  For an upstream PR, cherry-pick the patch
commits alone onto `main`; the harness does not go upstream.

## Equivalence test

`tests/merge_equivalence.rs` builds 256 random cases (1 to 2,000 segments, empty and
one-document segments, postings lists over the 128-document block edge, a term over 128 times
in one document, positions / frequencies only / neither, several text fields, 0 %, 10 % and
100 % deleted, an index sort), merges each, and checks:

1. each merged file (postings, positions, terms, field norms, fast fields, store) hashes the
   same as on the harness base, from `tests/merge_equivalence/hashes-{sstable,fst}.txt`;
2. the merge equals a direct one-segment index of the alive documents: terms, doc ids, term
   frequencies, positions, field norms, fast fields, stored docs, BM25 scores, and term,
   phrase and boolean query results;
3. two merges of the same inputs give the same bytes.

It also fails if no seed covers one of its input classes.

```bash
cargo test --release --test merge_equivalence --features quickwit   # the sstable term dictionary
cargo test --release --test merge_equivalence                       # the fst term dictionary
```

`MERGE_EQUIV_SEEDS=N` runs more seeds.  `MERGE_EQUIV_RECORD=1` rewrites the hash file: do it on
the harness base only, never on a patch.  A patch that is meant to change a file format must
say so, and then only the direct-index check applies.

Negative control: branch `merge-bench-control-shift` adds 1 to one position in the merge.
The test fails on it, with the `pos` hash and the positions of one term both reported.

## Merge and query benches

`benches/merge_bench.rs`; documents of 100 words from a 60,000-word vocabulary with Zipf
weights.

| Shape | Inputs | Notes |
|---|---|---|
| S1 | 11,450 x 1,000 docs | positions; the target workload |
| S1q | 1,000 x 1,000 docs | positions; a quick loop |
| S2 | 10 x 100,000 docs | positions; few large inputs |
| S3 | S1q | 10 % deleted, the per-document path |
| S4 | S1q | index sort, the doc id map path |
| S5 | S1q | frequencies only |
| query | merged S2 | term, phrase, boolean (AND), top-10 of a 3-term OR: p50 and p99 |

```bash
cargo bench --bench merge_bench --features quickwit -- merge S1q
cargo bench --bench merge_bench --features quickwit -- query
cargo bench --bench merge_bench --features quickwit -- hash S1q
```

Inputs are built on all cores and are not timed.  The merge is one timed call of
`merge_filtered_segments` into a `RamDirectory`.

## The A/B

Run on a host with nothing else running, from the root of a clone, with `perf` installed.
One command per shape, 5 interleaved runs of each side:

```bash
merge-bench/ab.sh -o ../ab/<name>-S1  merge-bench-harness <patch-branch> S1
merge-bench/ab.sh -o ../ab/<name>-S1q merge-bench-harness <patch-branch> S1q
merge-bench/ab.sh -o ../ab/<name>-S2  merge-bench-harness <patch-branch> S2
merge-bench/ab.sh -o ../ab/<name>-S3  merge-bench-harness <patch-branch> S3
merge-bench/ab.sh -o ../ab/<name>-S4  merge-bench-harness <patch-branch> S4
merge-bench/ab.sh -o ../ab/<name>-S5  merge-bench-harness <patch-branch> S5
merge-bench/ab.sh -o ../ab/<name>-q   merge-bench-harness <patch-branch> query
```

Several shapes can share one command (`... <patch-branch> S1 S2 S3 S4 S5 query`).  Use
`merge-bench-harness-0.27` and the 0.27 copy of the patch for the 0.27 check.  `-` in place of
the patch measures the base alone.

Each run builds both refs with the same flags (frame pointers, line tables; the base's
`Cargo.lock` for both), runs each shape 5 times per side under `perf stat` with the counters on
for the merge alone, records one CPU profile per side, hashes each side's merged files, and
prints `summary.txt`: median wall and CPU time with spread ((max - min) / median), median
`instructions:u`, the top CPU frames, whether the merged files are the same, and the keep rule:

- keep if, on S1, the median wall time improves by more than the larger spread of the two
  sides and the instruction count falls;
- and no other shape, and no query p50 or p99, gets worse by more than the larger spread of its
  two sides.

`MERGE_AB_CARGO` replaces `cargo` (for example a wrapper that builds in a container; it must
see the output directory at the same path), and `MERGE_AB_FEATURES` the features (default
`quickwit`).
