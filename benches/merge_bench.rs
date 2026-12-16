//! Merge and query bench: many small in-memory segments merged into one.
//!
//! The bench builds its input segments in parallel (not timed), then times one call of
//! `merge_filtered_segments` into a `RamDirectory`.  It prints one `RESULT` line per run.
//!
//! ```text
//! cargo bench --bench merge_bench -- merge <SHAPE>   # one merge of SHAPE
//! cargo bench --bench merge_bench -- query           # the query sets over a merged S2
//! cargo bench --bench merge_bench -- hash <SHAPE>    # a hash of each merged file
//! ```
//!
//! Shapes (documents of 100 words from a 60,000-word vocabulary with Zipf weights):
//!
//! | Shape | Inputs              | Notes                        |
//! |-------|---------------------|------------------------------|
//! | S1    | 11,450 x 1,000 docs | positions                    |
//! | S1q   | 1,000 x 1,000 docs  | positions                    |
//! | S2    | 10 x 100,000 docs   | positions                    |
//! | S3    | S1q                 | 10 % of the documents deleted |
//! | S4    | S1q                 | index sort on a fast field   |
//! | S5    | S1q                 | frequencies only             |
//!
//! `MERGE_BENCH_CTL=<ctl fifo>,<ack fifo>` names the fifos of `perf stat --control` or
//! `perf record --control`.  The bench enables the counters for the merge alone (or the query
//! sets alone), so a `perf` started with `--delay=-1` counts only that part.
//!
//! `MERGE_BENCH_THREADS` sets the threads that build the inputs (default: all cores).

use std::fmt::Write as _;
use std::fs::{File, OpenOptions};
use std::io::{BufRead, BufReader, Write};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;
use std::time::Instant;

use tantivy::collector::{Count, TopDocs};
use tantivy::directory::{OwnedBytes, RamDirectory};
use tantivy::fastfield::{write_alive_bitset, AliveBitSet};
use tantivy::indexer::merge_filtered_segments;
use tantivy::query::{BooleanQuery, Occur, PhraseQuery, Query, TermQuery};
use tantivy::schema::{
    Field, IndexRecordOption, NumericOptions, Schema, TextFieldIndexing, TextOptions,
};
use tantivy::{
    BitSet, Directory, HasLen, Index, IndexSettings, IndexSortByField, Order, ReloadPolicy,
    Segment, TantivyDocument, Term,
};

const VOCABULARY: usize = 60_000;
const WORDS: usize = 100;
const WRITER_BUDGET: usize = 50_000_000;

/// One bench input shape.
#[derive(Clone, Copy, Debug)]
struct Shape {
    name: &'static str,
    segments: usize,
    docs_per_segment: usize,
    record: IndexRecordOption,
    /// Documents deleted at the merge, per thousand.
    deleted_per_mille: u64,
    sorted: bool,
}

const SHAPES: &[Shape] = &[
    Shape {
        name: "S1",
        segments: 11_450,
        docs_per_segment: 1_000,
        record: IndexRecordOption::WithFreqsAndPositions,
        deleted_per_mille: 0,
        sorted: false,
    },
    Shape {
        name: "S1q",
        segments: 1_000,
        docs_per_segment: 1_000,
        record: IndexRecordOption::WithFreqsAndPositions,
        deleted_per_mille: 0,
        sorted: false,
    },
    Shape {
        name: "S2",
        segments: 10,
        docs_per_segment: 100_000,
        record: IndexRecordOption::WithFreqsAndPositions,
        deleted_per_mille: 0,
        sorted: false,
    },
    Shape {
        name: "S3",
        segments: 1_000,
        docs_per_segment: 1_000,
        record: IndexRecordOption::WithFreqsAndPositions,
        deleted_per_mille: 100,
        sorted: false,
    },
    Shape {
        name: "S4",
        segments: 1_000,
        docs_per_segment: 1_000,
        record: IndexRecordOption::WithFreqsAndPositions,
        deleted_per_mille: 0,
        sorted: true,
    },
    Shape {
        name: "S5",
        segments: 1_000,
        docs_per_segment: 1_000,
        record: IndexRecordOption::WithFreqs,
        deleted_per_mille: 0,
        sorted: false,
    },
];

/// The splitmix64 finalizer, a bijection on `u64`.
fn mix(mut z: u64) -> u64 {
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// A splitmix64 generator.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        mix(self.0)
    }

    fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }

    fn unit(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1u64 << 53) as f64
    }
}

/// The vocabulary and its cumulative Zipf weights (exponent 1).
struct Text {
    words: Vec<String>,
    cumulative: Vec<f64>,
}

impl Text {
    fn new() -> Text {
        let mut rng = Rng(7);
        let words = (0..VOCABULARY)
            .map(|i| {
                let letters = 3 + rng.below(6);
                let mut word = String::from("w");
                for _ in 0..letters {
                    word.push(char::from(b'a' + rng.below(26) as u8));
                }
                let _ = write!(word, "{i}");
                word
            })
            .collect();
        let mut sum = 0.0;
        let cumulative = (0..VOCABULARY)
            .map(|rank| {
                sum += 1.0 / (rank + 1) as f64;
                sum
            })
            .collect();
        Text { words, cumulative }
    }

    fn rank(&self, rng: &mut Rng) -> usize {
        let total = self.cumulative[VOCABULARY - 1];
        let at = rng.unit() * total;
        self.cumulative
            .partition_point(|&c| c <= at)
            .min(VOCABULARY - 1)
    }

    /// The ranks of the words of document `doc`: a function of `doc` alone.
    fn ranks(&self, doc: u64) -> Vec<usize> {
        let mut rng = Rng(doc.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1);
        (0..WORDS).map(|_| self.rank(&mut rng)).collect()
    }

    fn body(&self, doc: u64) -> String {
        let mut out = String::with_capacity(WORDS * 12);
        for (n, rank) in self.ranks(doc).into_iter().enumerate() {
            if n > 0 {
                out.push(' ');
            }
            out.push_str(&self.words[rank]);
        }
        out
    }
}

struct Fields {
    schema: Schema,
    body: Field,
    key: Option<Field>,
}

fn fields(shape: &Shape) -> Fields {
    let mut builder = Schema::builder();
    let body = builder.add_text_field(
        "body",
        TextOptions::default().set_indexing_options(
            TextFieldIndexing::default()
                .set_tokenizer("default")
                .set_index_option(shape.record),
        ),
    );
    let key = shape
        .sorted
        .then(|| builder.add_u64_field("key", NumericOptions::default().set_fast()));
    Fields {
        schema: builder.build(),
        body,
        key,
    }
}

fn settings(shape: &Shape) -> IndexSettings {
    let mut settings = IndexSettings::default();
    if shape.sorted {
        settings.sort_by_field = Some(IndexSortByField {
            field: "key".to_string(),
            order: Order::Asc,
        });
    }
    settings
}

fn is_deleted(shape: &Shape, doc: u64) -> bool {
    shape.deleted_per_mille > 0 && mix(doc ^ 0xDE1E_7ED0) % 1000 < shape.deleted_per_mille
}

/// Builds the input segments of `shape` on all cores.
fn build_inputs(shape: &Shape, text: &Text) -> Vec<Segment> {
    let fields = fields(shape);
    let settings = settings(shape);
    let threads = std::env::var("MERGE_BENCH_THREADS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or_else(|| std::thread::available_parallelism().map_or(8, |n| n.get()));
    let next = AtomicUsize::new(0);
    let built: Mutex<Vec<(usize, Segment)>> = Mutex::new(Vec::with_capacity(shape.segments));
    std::thread::scope(|scope| {
        for _ in 0..threads {
            scope.spawn(|| loop {
                let s = next.fetch_add(1, Ordering::Relaxed);
                if s >= shape.segments {
                    break;
                }
                let mut writer = Index::builder()
                    .schema(fields.schema.clone())
                    .settings(settings.clone())
                    .single_segment_index_writer(RamDirectory::create(), WRITER_BUDGET)
                    .unwrap();
                for d in 0..shape.docs_per_segment {
                    let doc_id = (s * shape.docs_per_segment + d) as u64;
                    let mut doc = TantivyDocument::default();
                    doc.add_text(fields.body, text.body(doc_id));
                    if let Some(key) = fields.key {
                        doc.add_u64(key, mix(doc_id));
                    }
                    writer.add_document(doc).unwrap();
                }
                let index = writer.finalize().unwrap();
                let segment = index.searchable_segments().unwrap().remove(0);
                built.lock().unwrap().push((s, segment));
            });
        }
    });
    let mut built = built.into_inner().unwrap();
    built.sort_by_key(|(s, _)| *s);
    built.into_iter().map(|(_, segment)| segment).collect()
}

/// The alive set of each input of `shape`, or `None` for an input with no deletes.
fn filters(shape: &Shape, segments: &[Segment]) -> Vec<Option<AliveBitSet>> {
    segments
        .iter()
        .enumerate()
        .map(|(s, segment)| {
            if shape.deleted_per_mille == 0 {
                return None;
            }
            let max_doc = segment.meta().max_doc();
            let mut bitset = BitSet::with_max_value_and_full(max_doc);
            for d in 0..max_doc {
                if is_deleted(shape, (s * shape.docs_per_segment) as u64 + d as u64) {
                    bitset.remove(d);
                }
            }
            let mut bytes = Vec::new();
            write_alive_bitset(&bitset, &mut bytes).unwrap();
            Some(AliveBitSet::open(OwnedBytes::new(bytes)))
        })
        .collect()
}

/// The `perf --control` fifos, if `MERGE_BENCH_CTL` names them.
struct PerfControl(Option<(File, BufReader<File>)>);

impl PerfControl {
    fn from_env() -> PerfControl {
        let Ok(spec) = std::env::var("MERGE_BENCH_CTL") else {
            return PerfControl(None);
        };
        let (ctl, ack) = spec.split_once(',').expect("MERGE_BENCH_CTL=<ctl>,<ack>");
        let ctl = OpenOptions::new().write(true).open(ctl).unwrap();
        let ack = BufReader::new(File::open(ack).unwrap());
        PerfControl(Some((ctl, ack)))
    }

    fn send(&mut self, command: &str) {
        if let Some((ctl, ack)) = &mut self.0 {
            ctl.write_all(command.as_bytes()).unwrap();
            ctl.write_all(b"\n").unwrap();
            ctl.flush().unwrap();
            let mut line = String::new();
            ack.read_line(&mut line).unwrap();
        }
    }
}

/// The CPU seconds of this process so far, user and system, from `/proc/self/stat`.
fn cpu_seconds() -> f64 {
    let Ok(stat) = std::fs::read_to_string("/proc/self/stat") else {
        return f64::NAN;
    };
    // The fields after the command name, which may hold spaces, start after the last ')'.
    let rest = &stat[stat.rfind(')').unwrap() + 2..];
    let fields: Vec<&str> = rest.split(' ').collect();
    // utime and stime are fields 14 and 15 of the whole line, 12 and 13 here (from 1).
    let ticks: u64 = fields[11].parse::<u64>().unwrap() + fields[12].parse::<u64>().unwrap();
    // USER_HZ is 100 on every Linux target this bench runs on.
    ticks as f64 / 100.0
}

fn peak_rss_mib() -> f64 {
    let status = std::fs::read_to_string("/proc/self/status").unwrap_or_default();
    status
        .lines()
        .find_map(|l| l.strip_prefix("VmHWM:"))
        .and_then(|v| v.trim().trim_end_matches("kB").trim().parse::<f64>().ok())
        .map_or(f64::NAN, |kb| kb / 1024.0)
}

fn shape(name: &str) -> Shape {
    *SHAPES
        .iter()
        .find(|s| s.name.eq_ignore_ascii_case(name))
        .unwrap_or_else(|| panic!("no shape {name}; the shapes are S1 S1q S2 S3 S4 S5"))
}

/// Merges the inputs of `shape`, timing the merge alone.
fn merge(shape: &Shape, text: &Text, ctl: &mut PerfControl) -> (Index, RamDirectory, String) {
    let t = Instant::now();
    let segments = build_inputs(shape, text);
    let filters = filters(shape, &segments);
    let build_s = t.elapsed().as_secs_f64();
    let settings = segments[0].index().settings().clone();
    let ram = RamDirectory::create();
    eprintln!("PHASE merge-begin {}", shape.name);
    ctl.send("enable");
    let cpu0 = cpu_seconds();
    let t = Instant::now();
    let index = merge_filtered_segments(&segments, settings, filters, ram.clone()).unwrap();
    let wall = t.elapsed().as_secs_f64();
    let cpu = cpu_seconds() - cpu0;
    ctl.send("disable");
    eprintln!("PHASE merge-end {}", shape.name);
    let bytes: usize = index
        .load_metas()
        .unwrap()
        .list_segment_files()
        .iter()
        .filter_map(|p| ram.open_read(p).ok().map(|f| f.len()))
        .sum();
    let line = format!(
        "RESULT mode=merge shape={} segments={} docs={} wall_s={wall:.3} cpu_s={cpu:.2} \
         build_s={build_s:.1} out_bytes={bytes} peak_rss_mib={:.0}",
        shape.name,
        segments.len(),
        index.reader().unwrap().searcher().num_docs(),
        peak_rss_mib(),
    );
    (index, ram, line)
}

fn fnv1a(bytes: &[u8]) -> u64 {
    let mut h = 0xCBF2_9CE4_8422_2325u64;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x0100_0000_01B3);
    }
    h
}

fn hash(shape: &Shape, text: &Text) {
    let (index, ram, line) = merge(shape, text, &mut PerfControl(None));
    println!("{line}");
    let mut files: Vec<_> = index
        .load_metas()
        .unwrap()
        .list_segment_files()
        .into_iter()
        .collect();
    files.sort();
    let mut out = format!("HASH shape={}", shape.name);
    for path in files {
        let ext = path.extension().and_then(|e| e.to_str()).unwrap_or("");
        // The list names a delete file even for a segment with no deletes.
        let Ok(file) = ram.open_read(&path) else {
            continue;
        };
        let bytes = file.read_bytes().unwrap();
        let _ = write!(out, " {ext}={:016x}", fnv1a(bytes.as_slice()));
    }
    println!("{out}");
}

/// The p-th percentile (0 to 100) of sorted `values`.
fn percentile(sorted: &[f64], p: f64) -> f64 {
    let at = ((p / 100.0) * (sorted.len() - 1) as f64).round() as usize;
    sorted[at]
}

/// Runs the term, phrase, boolean and top-k query sets over a merged S2.
fn query(text: &Text, ctl: &mut PerfControl) {
    let shape = shape("S2");
    let (index, _ram, line) = merge(&shape, text, &mut PerfControl(None));
    println!("{line}");
    let body = index.schema().get_field("body").unwrap();
    let reader = index
        .reader_builder()
        .reload_policy(ReloadPolicy::Manual)
        .try_into()
        .unwrap();
    let searcher = reader.searcher();
    let term = |rank: usize| Term::from_field_text(body, &text.words[rank]);
    let mut rng = Rng(0x000B_E7C4);
    // Phrases are word pairs and triples taken from real documents, so most of them match.
    let total_docs = (shape.segments * shape.docs_per_segment) as u64;
    let phrase_at = |len: usize, rng: &mut Rng| {
        let ranks = text.ranks(rng.below(total_docs));
        let start = rng.below((WORDS - len) as u64) as usize;
        ranks[start..start + len]
            .iter()
            .map(|&r| term(r))
            .collect::<Vec<_>>()
    };
    let mut sets: Vec<(&str, Vec<Box<dyn Query>>)> = Vec::new();
    let n = 400;
    sets.push((
        "term",
        (0..n)
            .map(|_| {
                let q: Box<dyn Query> = Box::new(TermQuery::new(
                    term(text.rank(&mut rng)),
                    IndexRecordOption::WithFreqs,
                ));
                q
            })
            .collect(),
    ));
    sets.push((
        "phrase",
        (0..n)
            .map(|i| {
                let q: Box<dyn Query> = Box::new(PhraseQuery::new(phrase_at(2 + i % 2, &mut rng)));
                q
            })
            .collect(),
    ));
    sets.push((
        "boolean",
        (0..n)
            .map(|_| {
                let a = term(text.rank(&mut rng));
                let b = term(text.rank(&mut rng));
                let q: Box<dyn Query> = Box::new(BooleanQuery::new(vec![
                    (
                        Occur::Must,
                        Box::new(TermQuery::new(a, IndexRecordOption::WithFreqs)),
                    ),
                    (
                        Occur::Must,
                        Box::new(TermQuery::new(b, IndexRecordOption::WithFreqs)),
                    ),
                ]));
                q
            })
            .collect(),
    ));
    sets.push((
        "topk",
        (0..n)
            .map(|_| {
                let clauses: Vec<(Occur, Box<dyn Query>)> = (0..3)
                    .map(|_| {
                        let q: Box<dyn Query> = Box::new(TermQuery::new(
                            term(text.rank(&mut rng)),
                            IndexRecordOption::WithFreqs,
                        ));
                        (Occur::Should, q)
                    })
                    .collect();
                let q: Box<dyn Query> = Box::new(BooleanQuery::new(clauses));
                q
            })
            .collect(),
    ));
    const PASSES: usize = 6;
    ctl.send("enable");
    for (kind, queries) in &sets {
        let mut micros = Vec::with_capacity(queries.len() * (PASSES - 1));
        let mut hits = 0u64;
        // The first pass warms the caches and is not counted.
        for pass in 0..PASSES {
            for q in queries {
                let t = Instant::now();
                let found = if *kind == "topk" {
                    searcher
                        .search(&**q, &TopDocs::with_limit(10).order_by_score())
                        .unwrap()
                        .len()
                } else {
                    searcher.search(&**q, &Count).unwrap()
                };
                let us = t.elapsed().as_secs_f64() * 1e6;
                if pass > 0 {
                    micros.push(us);
                    hits += found as u64;
                }
            }
        }
        micros.sort_by(|a, b| a.partial_cmp(b).unwrap());
        println!(
            "RESULT mode=query kind={kind} n={} p50_us={:.1} p99_us={:.1} hits={hits}",
            micros.len(),
            percentile(&micros, 50.0),
            percentile(&micros, 99.0),
        );
    }
    ctl.send("disable");
}

fn main() {
    // `cargo bench` passes `--bench`; the other arguments are ours.
    let args: Vec<String> = std::env::args()
        .skip(1)
        .filter(|a| a != "--bench")
        .collect();
    let text = Text::new();
    let mut ctl = PerfControl::from_env();
    match args
        .iter()
        .map(String::as_str)
        .collect::<Vec<_>>()
        .as_slice()
    {
        ["merge", name] => {
            let (_, _, line) = merge(&shape(name), &text, &mut ctl);
            println!("{line}");
        }
        ["hash", name] => hash(&shape(name), &text),
        ["query"] => query(&text, &mut ctl),
        _ => {
            eprintln!("usage: merge_bench merge <S1|S1q|S2|S3|S4|S5> | hash <SHAPE> | query");
            std::process::exit(2);
        }
    }
}
