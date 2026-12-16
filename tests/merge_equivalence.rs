//! Equivalence test for segment merges.
//!
//! Each seed builds a random set of small in-memory segments, merges them with
//! `merge_filtered_segments`, and checks the merged index two ways:
//!
//! 1. Against recorded hashes.  The hash of each output file (postings, positions, term
//!    dictionary, field norms, fast fields, store) must equal the hash that the base commit
//!    recorded for the same seed, in `tests/merge_equivalence/hashes-<termdict>.txt`.  A change
//!    to the merge that is meant to keep the file format must keep every hash.
//! 2. Against a direct index.  The alive documents of the same inputs, indexed into one segment
//!    with no merge, must give the same terms, document ids, term frequencies, positions, field
//!    norms, fast field values, stored documents, BM25 scores, and term, phrase and boolean query
//!    results.
//!
//! The inputs cover 1 to 2,000 segments, empty segments and segments of one document,
//! postings lists that cross the 128-document block edge, a term more than 128 times in one
//! document, fields with positions, with frequencies only and with neither, several text fields,
//! 0 %, 10 % and 100 % of the documents deleted, and an index sort.
//!
//! Environment:
//! - `MERGE_EQUIV_SEEDS=N` runs the seeds `0..N` (default 256).
//! - `MERGE_EQUIV_RECORD=1` writes the hash file from this build in place of comparing with it.
//!   Run it only on the base commit.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::path::PathBuf;

use tantivy::collector::TopDocs;
use tantivy::directory::{OwnedBytes, RamDirectory};
use tantivy::fastfield::{write_alive_bitset, AliveBitSet};
use tantivy::indexer::merge_filtered_segments;
use tantivy::postings::Postings;
use tantivy::query::{BooleanQuery, Occur, PhraseQuery, Query, TermQuery};
use tantivy::schema::{
    Field, IndexRecordOption, NumericOptions, Schema, TextFieldIndexing, TextOptions,
};
use tantivy::{
    BitSet, Directory, DocAddress, DocSet, Document, Index, IndexSettings, IndexSortByField, Order,
    Searcher, Segment, TantivyDocument, Term, TERMINATED,
};

/// The seeds that run when `MERGE_EQUIV_SEEDS` is not set.
const DEFAULT_SEEDS: u64 = 256;

/// The memory budget of each segment writer.
const WRITER_BUDGET: usize = 15_000_000;

/// A splitmix64 generator: small, fast and the same on every platform and version.
struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Rng {
        Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0xD1B5_4A32_D192_ED03)
    }

    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        mix(self.0)
    }

    /// A value in `0..n`.  `n` must not be 0.
    fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }

    /// A value in `lo..=hi`.
    fn range(&mut self, lo: u64, hi: u64) -> u64 {
        lo + self.below(hi - lo + 1)
    }

    /// True with probability `per_mille / 1000`.
    fn chance(&mut self, per_mille: u64) -> bool {
        self.below(1000) < per_mille
    }

    fn unit(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1u64 << 53) as f64
    }
}

/// The splitmix64 finalizer, a bijection on `u64`.
fn mix(mut z: u64) -> u64 {
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// A vocabulary with Zipf weights (exponent 1).
struct Vocabulary {
    words: Vec<String>,
    cumulative: Vec<f64>,
}

impl Vocabulary {
    fn new(size: usize) -> Vocabulary {
        let words = (0..size).map(|i| format!("w{i}")).collect();
        let mut sum = 0.0;
        let cumulative = (0..size)
            .map(|rank| {
                sum += 1.0 / (rank + 1) as f64;
                sum
            })
            .collect();
        Vocabulary { words, cumulative }
    }

    fn pick(&self, rng: &mut Rng) -> &str {
        let total = *self.cumulative.last().unwrap();
        let at = rng.unit() * total;
        let rank = self
            .cumulative
            .partition_point(|&c| c <= at)
            .min(self.words.len() - 1);
        &self.words[rank]
    }
}

/// One input document, with its key and whether it is alive at the merge.
struct Input {
    doc: TantivyDocument,
    key: u64,
    alive: bool,
}

/// One random case: the schema, the settings and the documents of each input segment.
struct Case {
    seed: u64,
    schema: Schema,
    settings: IndexSettings,
    text_fields: Vec<(Field, IndexRecordOption)>,
    /// The documents of each input segment, each with its key and its alive flag.
    segments: Vec<Vec<Input>>,
}

impl Case {
    fn new(seed: u64) -> Case {
        let mut rng = Rng::new(seed);
        let mut builder = Schema::builder();
        let num_fields = rng.range(1, 3) as usize;
        let mut text_fields = Vec::with_capacity(num_fields);
        for i in 0..num_fields {
            // The first field of most cases keeps positions, so phrases run on most seeds.
            let record = match (i, rng.below(5)) {
                (0, 0..=2) | (_, 0) => IndexRecordOption::WithFreqsAndPositions,
                (_, 1 | 2) => IndexRecordOption::WithFreqs,
                _ => IndexRecordOption::Basic,
            };
            let options = TextOptions::default().set_indexing_options(
                TextFieldIndexing::default()
                    .set_tokenizer("default")
                    .set_index_option(record),
            );
            let field = builder.add_text_field(&format!("t{i}"), options);
            text_fields.push((field, record));
        }
        let key_options = NumericOptions::default()
            .set_fast()
            .set_stored()
            .set_indexed();
        let key = builder.add_u64_field("key", key_options);
        let schema = builder.build();

        let mut settings = IndexSettings::default();
        if rng.chance(200) {
            let order = if rng.chance(500) {
                Order::Asc
            } else {
                Order::Desc
            };
            settings.sort_by_field = Some(IndexSortByField {
                field: "key".to_string(),
                order,
            });
        }

        // Most cases have few segments; one in ten has hundreds to 2,000.
        let num_segments = match rng.below(10) {
            0..=6 => rng.range(1, 20),
            7 | 8 => rng.range(21, 200),
            _ => rng.range(201, 2_000),
        } as usize;
        let total_docs = rng.range(1, 12_000);
        let avg = (total_docs / num_segments as u64).max(1);
        let delete_per_mille = match rng.below(4) {
            0 | 1 => 0,
            2 => 100,
            _ => 1000,
        };
        let vocabulary = Vocabulary::new(rng.range(20, 3_000) as usize);

        let mut next_key = 0u64;
        let mut segments = Vec::with_capacity(num_segments);
        for _ in 0..num_segments {
            let num_docs = match rng.below(10) {
                0 => 0,
                1 => 1,
                _ => rng.range(1, 2 * avg),
            };
            let mut docs = Vec::with_capacity(num_docs as usize);
            for _ in 0..num_docs {
                let mut doc = TantivyDocument::default();
                for &(field, _) in &text_fields {
                    doc.add_text(field, body(&mut rng, &vocabulary));
                }
                // A bijection keeps the keys unique, so a sort has no ties.
                let value = mix(seed ^ next_key.wrapping_mul(0x2545_F491_4F6C_DD1D));
                doc.add_u64(key, value);
                next_key += 1;
                let alive = !rng.chance(delete_per_mille);
                docs.push(Input {
                    doc,
                    key: value,
                    alive,
                });
            }
            segments.push(docs);
        }
        Case {
            seed,
            schema,
            settings,
            text_fields,
            segments,
        }
    }

    fn index(&self) -> tantivy::index::IndexBuilder {
        Index::builder()
            .schema(self.schema.clone())
            .settings(self.settings.clone())
    }

    /// Builds each input segment, and merges them with each one's alive set.
    fn merge(&self) -> Index {
        let mut segments: Vec<Segment> = Vec::with_capacity(self.segments.len());
        let mut filters = Vec::with_capacity(self.segments.len());
        for docs in &self.segments {
            let mut writer = self
                .index()
                .single_segment_index_writer(RamDirectory::create(), WRITER_BUDGET)
                .unwrap();
            for input in docs {
                writer.add_document(input.doc.clone()).unwrap();
            }
            let index = writer.finalize().unwrap();
            let segment = index.searchable_segments().unwrap().remove(0);
            filters.push(alive_set(segment.meta().max_doc(), docs, &self.settings));
            segments.push(segment);
        }
        merge_filtered_segments(
            &segments,
            self.settings.clone(),
            filters,
            RamDirectory::create(),
        )
        .unwrap()
    }

    /// Indexes the alive documents, in input order, into one segment with no merge.
    fn direct(&self) -> Index {
        let mut writer = self
            .index()
            .single_segment_index_writer(RamDirectory::create(), WRITER_BUDGET)
            .unwrap();
        for docs in &self.segments {
            for input in docs.iter().filter(|input| input.alive) {
                writer.add_document(input.doc.clone()).unwrap();
            }
        }
        writer.finalize().unwrap()
    }
}

/// The text of one field of one document: usually 1 to 40 words, sometimes none, and
/// sometimes one word more than 128 times among a few others.
fn body(rng: &mut Rng, vocabulary: &Vocabulary) -> String {
    let mut out = String::new();
    let mut push = |word: &str| {
        if !out.is_empty() {
            out.push(' ');
        }
        out.push_str(word);
    };
    match rng.below(100) {
        0..=7 => {}
        8..=10 => {
            let heavy = vocabulary.pick(rng).to_string();
            let repeats = rng.range(129, 400);
            for _ in 0..repeats {
                push(&heavy);
                if rng.chance(100) {
                    push(vocabulary.pick(rng));
                }
            }
        }
        _ => {
            for _ in 0..rng.range(1, 40) {
                push(vocabulary.pick(rng));
            }
        }
    }
    out
}

/// The alive set of one input segment, or `None` when every document is alive.
///
/// With an index sort, the segment's documents are in key order, so the flags are mapped
/// through the keys.
fn alive_set(max_doc: u32, docs: &[Input], settings: &IndexSettings) -> Option<AliveBitSet> {
    if docs.iter().all(|input| input.alive) {
        return None;
    }
    let mut flags: Vec<(u64, bool)> = docs.iter().map(|i| (i.key, i.alive)).collect();
    if let Some(sort) = &settings.sort_by_field {
        flags.sort_by_key(|(k, _)| *k);
        if sort.order.is_desc() {
            flags.reverse();
        }
    }
    let mut bitset = BitSet::with_max_value_and_full(max_doc);
    for (doc, (_, alive)) in flags.iter().enumerate() {
        if !alive {
            bitset.remove(doc as u32);
        }
    }
    let mut bytes = Vec::new();
    write_alive_bitset(&bitset, &mut bytes).unwrap();
    Some(AliveBitSet::open(OwnedBytes::new(bytes)))
}

/// The FNV-1a hash of each file of the index's one segment, by file extension.
fn file_hashes(index: &Index) -> BTreeMap<String, u64> {
    let metas = index.load_metas().unwrap();
    assert!(
        metas.segments.len() <= 1,
        "a merge gave more than one segment"
    );
    let mut hashes = BTreeMap::new();
    for path in metas.list_segment_files() {
        let ext = path
            .extension()
            .and_then(|e| e.to_str())
            .unwrap_or("")
            .to_string();
        // The list names a delete file even for a segment with no deletes.
        let Ok(file) = index.directory().open_read(&path) else {
            continue;
        };
        hashes.insert(ext, fnv1a(file.read_bytes().unwrap().as_slice()));
    }
    hashes
}

fn fnv1a(bytes: &[u8]) -> u64 {
    let mut h = 0xCBF2_9CE4_8422_2325u64;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x0100_0000_01B3);
    }
    h
}

fn format_hashes(hashes: &BTreeMap<String, u64>) -> String {
    let mut line = String::new();
    for (ext, h) in hashes {
        let _ = write!(line, " {ext}={h:016x}");
    }
    line
}

/// What one seed gives: its line of file hashes, the first difference from the direct index,
/// and the input classes that it covers.
struct Outcome {
    seed: u64,
    hashes: String,
    direct: Result<(), String>,
    covers: BTreeSet<&'static str>,
}

/// The input classes that the seeds must cover between them.
const CLASSES: &[&str] = &[
    "over 1,000 segments",
    "an empty segment",
    "a segment of 1 doc",
    "a postings list over 128 docs",
    "a term over 128 times in a doc",
    "positions",
    "frequencies only",
    "no frequencies",
    "several text fields",
    "0 % deleted",
    "10 % deleted",
    "100 % deleted",
    "an index sort",
    "a stacked merge",
];

/// The classes of `case` that its inputs alone show.
fn input_classes(case: &Case) -> BTreeSet<&'static str> {
    let mut covers = BTreeSet::new();
    let docs: Vec<&Input> = case.segments.iter().flatten().collect();
    let deleted = docs.iter().filter(|i| !i.alive).count();
    let mut add = |yes: bool, class: &'static str| {
        if yes {
            covers.insert(class);
        }
    };
    add(case.segments.len() > 1_000, "over 1,000 segments");
    add(
        case.segments.iter().any(|s| s.is_empty()),
        "an empty segment",
    );
    add(
        case.segments.iter().any(|s| s.len() == 1),
        "a segment of 1 doc",
    );
    for &(_, record) in &case.text_fields {
        add(record.has_positions(), "positions");
        add(
            record.has_freq() && !record.has_positions(),
            "frequencies only",
        );
        add(!record.has_freq(), "no frequencies");
    }
    add(case.text_fields.len() > 1, "several text fields");
    add(!docs.is_empty() && deleted == 0, "0 % deleted");
    add(deleted > 0 && deleted < docs.len(), "10 % deleted");
    add(!docs.is_empty() && deleted == docs.len(), "100 % deleted");
    let sorted = case.settings.sort_by_field.is_some();
    add(sorted, "an index sort");
    add(
        !sorted && deleted == 0 && case.segments.len() > 1,
        "a stacked merge",
    );
    covers
}

fn run_seed(seed: u64) -> Outcome {
    let case = Case::new(seed);
    let merged = case.merge();
    let hashes = format_hashes(&file_hashes(&merged));
    // A merge must also give the same bytes when it runs twice.
    let again = format_hashes(&file_hashes(&case.merge()));
    assert_eq!(
        hashes, again,
        "seed {seed}: two merges of the same inputs differ"
    );
    let mut covers = input_classes(&case);
    let direct = compare(&case, &merged, &case.direct(), &mut covers);
    Outcome {
        seed,
        hashes,
        direct,
        covers,
    }
}

macro_rules! ensure_eq {
    ($left:expr, $right:expr, $($what:tt)+) => {{
        let (l, r) = (&$left, &$right);
        if l != r {
            return Err(format!("{}: merged {:?}, direct {:?}", format!($($what)+), l, r));
        }
    }};
}

/// The first difference between the merged index and the direct index, if any.
fn compare(
    case: &Case,
    merged: &Index,
    direct: &Index,
    covers: &mut BTreeSet<&'static str>,
) -> Result<(), String> {
    let m = merged.reader().unwrap().searcher();
    let d = direct.reader().unwrap().searcher();
    ensure_eq!(m.num_docs(), d.num_docs(), "num_docs");
    let m_readers = m.segment_readers();
    let d_readers = d.segment_readers();
    ensure_eq!(m_readers.len(), d_readers.len(), "segment count");
    let (Some(mr), Some(dr)) = (m_readers.first(), d_readers.first()) else {
        return Ok(());
    };
    ensure_eq!(mr.max_doc(), dr.max_doc(), "max_doc");
    ensure_eq!(
        mr.num_deleted_docs(),
        0,
        "deleted docs in the merged segment"
    );
    let max_doc = dr.max_doc();

    let m_keys = mr.fast_fields().u64("key").unwrap();
    let d_keys = dr.fast_fields().u64("key").unwrap();
    for doc in 0..max_doc {
        ensure_eq!(
            m_keys.first(doc),
            d_keys.first(doc),
            "fast field key of doc {doc}"
        );
        let m_doc: TantivyDocument = m.doc(DocAddress::new(0, doc)).unwrap();
        let d_doc: TantivyDocument = d.doc(DocAddress::new(0, doc)).unwrap();
        ensure_eq!(
            m_doc.to_json(&case.schema),
            d_doc.to_json(&case.schema),
            "stored doc {doc}"
        );
    }

    let has_deletes = case.segments.iter().flatten().any(|input| !input.alive);
    let mut probe = Rng::new(case.seed ^ 0x5EED);
    for &(field, record) in &case.text_fields {
        let m_norms = mr.get_fieldnorms_reader(field).unwrap();
        let d_norms = dr.get_fieldnorms_reader(field).unwrap();
        for doc in 0..max_doc {
            ensure_eq!(
                m_norms.fieldnorm_id(doc),
                d_norms.fieldnorm_id(doc),
                "field norm of {field:?} doc {doc}"
            );
        }
        let m_inv = mr.inverted_index(field).unwrap();
        let d_inv = dr.inverted_index(field).unwrap();
        if !has_deletes {
            // With deletes, the merge estimates the token count from the field norms.
            ensure_eq!(
                m_inv.total_num_tokens(),
                d_inv.total_num_tokens(),
                "total_num_tokens of {field:?}"
            );
        }
        let mut m_terms = m_inv.terms().stream().unwrap();
        let mut d_terms = d_inv.terms().stream().unwrap();
        let mut terms = Vec::new();
        loop {
            let (m_more, d_more) = (m_terms.advance(), d_terms.advance());
            ensure_eq!(m_more, d_more, "term stream length of {field:?}");
            if !m_more {
                break;
            }
            ensure_eq!(m_terms.key(), d_terms.key(), "term of {field:?}");
            let (mi, di) = (m_terms.value().clone(), d_terms.value().clone());
            ensure_eq!(mi.doc_freq, di.doc_freq, "doc_freq of {:?}", m_terms.key());
            if mi.doc_freq > 128 {
                covers.insert("a postings list over 128 docs");
            }
            let mut mp = m_inv.read_postings_from_terminfo(&mi, record).unwrap();
            let mut dp = d_inv.read_postings_from_terminfo(&di, record).unwrap();
            let (mut m_pos, mut d_pos) = (Vec::new(), Vec::new());
            loop {
                ensure_eq!(mp.doc(), dp.doc(), "doc of {:?}", m_terms.key());
                if mp.doc() == TERMINATED {
                    break;
                }
                if record.has_freq() {
                    ensure_eq!(mp.term_freq(), dp.term_freq(), "tf of {:?}", m_terms.key());
                    if mp.term_freq() > 128 {
                        covers.insert("a term over 128 times in a doc");
                    }
                }
                if record.has_positions() {
                    mp.positions(&mut m_pos);
                    dp.positions(&mut d_pos);
                    ensure_eq!(
                        m_pos,
                        d_pos,
                        "positions of {:?} doc {}",
                        m_terms.key(),
                        mp.doc()
                    );
                }
                mp.advance();
                dp.advance();
            }
            terms.push(m_terms.key().to_vec());
        }
        compare_queries(&m, &d, field, record, &terms, has_deletes, &mut probe)?;
    }
    Ok(())
}

/// Runs term, phrase and boolean queries on both indexes and compares their scored results.
fn compare_queries(
    m: &Searcher,
    d: &Searcher,
    field: Field,
    record: IndexRecordOption,
    terms: &[Vec<u8>],
    has_deletes: bool,
    probe: &mut Rng,
) -> Result<(), String> {
    if terms.is_empty() {
        return Ok(());
    }
    let term = |rng: &mut Rng| {
        let bytes = &terms[rng.below(terms.len() as u64) as usize];
        Term::from_field_bytes(field, bytes)
    };
    for _ in 0..24 {
        let a = term(probe);
        let b = term(probe);
        let c = term(probe);
        let mut queries: Vec<(&str, Box<dyn Query>)> = vec![
            (
                "term",
                Box::new(TermQuery::new(a.clone(), IndexRecordOption::WithFreqs)),
            ),
            (
                "boolean",
                Box::new(BooleanQuery::new(vec![
                    (Occur::Must, Box::new(TermQuery::new(a.clone(), record))),
                    (Occur::Should, Box::new(TermQuery::new(b.clone(), record))),
                    (Occur::MustNot, Box::new(TermQuery::new(c.clone(), record))),
                ])),
            ),
            (
                "union",
                Box::new(BooleanQuery::new(vec![
                    (Occur::Should, Box::new(TermQuery::new(a.clone(), record))),
                    (Occur::Should, Box::new(TermQuery::new(b.clone(), record))),
                ])),
            ),
        ];
        if record.has_positions() {
            queries.push((
                "phrase",
                Box::new(PhraseQuery::new(vec![a.clone(), b.clone()])),
            ));
            queries.push(("phrase3", Box::new(PhraseQuery::new(vec![a.clone(), a, b]))));
        }
        for (kind, query) in queries {
            let limit = (d.num_docs() as usize).max(1);
            let collector = TopDocs::with_limit(limit).order_by_score();
            let mut mr = m.search(&*query, &collector).unwrap();
            let mut dr = d.search(&*query, &collector).unwrap();
            if has_deletes {
                // The merged token count is an estimate, so scores may differ a little and the
                // order with them.  The documents must be the same.
                mr.sort_by_key(|(_, addr)| addr.doc_id);
                dr.sort_by_key(|(_, addr)| addr.doc_id);
                let m_docs: BTreeSet<u32> = mr.iter().map(|(_, a)| a.doc_id).collect();
                let d_docs: BTreeSet<u32> = dr.iter().map(|(_, a)| a.doc_id).collect();
                ensure_eq!(m_docs, d_docs, "{kind} query docs");
                for ((ms, _), (ds, _)) in mr.iter().zip(&dr) {
                    if (ms - ds).abs() > 0.02 * ds.abs().max(1e-3) {
                        return Err(format!("{kind} query score: merged {ms}, direct {ds}"));
                    }
                }
            } else {
                let m_bits: Vec<(u32, u32)> =
                    mr.iter().map(|(s, a)| (s.to_bits(), a.doc_id)).collect();
                let d_bits: Vec<(u32, u32)> =
                    dr.iter().map(|(s, a)| (s.to_bits(), a.doc_id)).collect();
                ensure_eq!(m_bits, d_bits, "{kind} query (score bits, doc)");
            }
        }
    }
    Ok(())
}

fn hash_file() -> PathBuf {
    let termdict = if cfg!(feature = "quickwit") {
        "sstable"
    } else {
        "fst"
    };
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join("merge_equivalence")
        .join(format!("hashes-{termdict}.txt"))
}

fn run_all(seeds: u64) -> Vec<Outcome> {
    let threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4)
        .min(seeds as usize)
        .max(1);
    let mut outcomes: Vec<Outcome> = std::thread::scope(|scope| {
        let handles: Vec<_> = (0..threads)
            .map(|t| {
                scope.spawn(move || {
                    (t as u64..seeds)
                        .step_by(threads)
                        .map(run_seed)
                        .collect::<Vec<_>>()
                })
            })
            .collect();
        handles
            .into_iter()
            .flat_map(|h| h.join().unwrap())
            .collect()
    });
    outcomes.sort_by_key(|o| o.seed);
    outcomes
}

#[test]
fn merge_equals_base_and_direct_index() {
    let seeds = std::env::var("MERGE_EQUIV_SEEDS")
        .ok()
        .map(|s| s.parse().unwrap())
        .unwrap_or(DEFAULT_SEEDS);
    let outcomes = run_all(seeds);

    let failures: Vec<String> = outcomes
        .iter()
        .filter_map(|o| {
            o.direct
                .as_ref()
                .err()
                .map(|e| format!("seed {}: {e}", o.seed))
        })
        .collect();
    let mut counts: BTreeMap<&str, usize> = CLASSES.iter().map(|c| (*c, 0)).collect();
    for class in outcomes.iter().flat_map(|o| &o.covers) {
        *counts.get_mut(class).unwrap() += 1;
    }
    eprintln!("seeds by input class: {counts:?}");
    let missing: Vec<&&str> = counts
        .iter()
        .filter(|(_, n)| **n == 0)
        .map(|(c, _)| c)
        .collect();
    assert!(
        missing.is_empty(),
        "no seed covers {missing:?}; run more seeds"
    );
    let path = hash_file();
    let mut lines = String::new();
    for o in &outcomes {
        let _ = writeln!(lines, "{}{}", o.seed, o.hashes);
    }
    if std::env::var("MERGE_EQUIV_RECORD").as_deref() == Ok("1") {
        assert!(
            failures.is_empty(),
            "the base differs from the direct index:\n{}",
            failures.join("\n")
        );
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(&path, lines).unwrap();
        return;
    }
    let recorded = std::fs::read_to_string(&path).unwrap_or_else(|e| {
        panic!(
            "no recorded hashes at {}: {e}; record them on the base",
            path.display()
        )
    });
    let recorded: BTreeMap<u64, &str> = recorded
        .lines()
        .filter_map(|l| {
            let (seed, rest) = l.split_once(' ')?;
            Some((seed.parse().ok()?, rest))
        })
        .collect();
    let mut hash_failures = Vec::new();
    for o in &outcomes {
        match recorded.get(&o.seed) {
            Some(base) if o.hashes.trim_start() == *base => {}
            Some(base) => hash_failures.push(format!(
                "seed {}: files differ from the base\n  base: {base}\n  this: {}",
                o.seed,
                o.hashes.trim_start()
            )),
            None => hash_failures.push(format!("seed {}: no recorded hashes", o.seed)),
        }
    }
    let all: Vec<String> = hash_failures.into_iter().chain(failures).collect();
    assert!(
        all.is_empty(),
        "{} of {} seeds fail:\n{}",
        all.len(),
        outcomes.len(),
        all.join("\n")
    );
}
