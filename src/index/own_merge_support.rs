//! Shared support for the own tests of the stacked merge: build segments from word lists,
//! merge them with `merge_filtered_segments` on the calling thread, and check the merged
//! index against the alive input docs.

use std::collections::BTreeMap;

use crate::directory::RamDirectory;
use crate::fastfield::AliveBitSet;
use crate::indexer::{merge_filtered_segments, NoMergePolicy};
use crate::postings::Postings;
use crate::schema::{
    Field, IndexRecordOption, Schema, TextFieldIndexing, TextOptions, STORED, TEXT,
};
use crate::{
    DocSet, Index, IndexSettings, IndexWriter, Searcher, Term, TantivyDocument, TERMINATED,
};

/// This base has no block path to count.
fn take_block_remap_calls() -> usize {
    0
}

/// The input segment: its docs (words separated by one space) and the local doc ids deleted.
#[derive(Debug, Clone, Default)]
pub(super) struct SegSpec {
    pub docs: Vec<String>,
    pub deleted: Vec<u32>,
}

impl SegSpec {
    pub fn new(docs: Vec<String>) -> SegSpec {
        SegSpec {
            docs,
            deleted: Vec::new(),
        }
    }

    pub fn with_deleted(mut self, deleted: Vec<u32>) -> SegSpec {
        self.deleted = deleted;
        self
    }
}

pub(super) struct Fields {
    pub basic: Field,
    pub freqs: Field,
    pub pos: Field,
    pub id: Field,
}

fn schema() -> (Schema, Fields) {
    let mut builder = Schema::builder();
    let text_with = |option| {
        TextOptions::default()
            .set_indexing_options(TextFieldIndexing::default().set_index_option(option))
    };
    let basic = builder.add_text_field("basic", text_with(IndexRecordOption::Basic));
    let freqs = builder.add_text_field("freqs", text_with(IndexRecordOption::WithFreqs));
    let pos = builder.add_text_field("pos", TEXT);
    let id = builder.add_u64_field("id", STORED);
    (
        builder.build(),
        Fields {
            basic,
            freqs,
            pos,
            id,
        },
    )
}

/// The outcome of one merge: the merged index and how many posting lists took the block path.
pub(super) struct Merged {
    pub index: Index,
    pub fields: Fields,
    #[allow(dead_code)]
    pub block_calls: usize,
    /// The global input ids of the alive docs, in the order of the merged doc ids.
    pub alive_ids: Vec<u64>,
    /// `docs[id]` is the text of input doc `id`.
    pub texts: Vec<String>,
}

/// Builds one segment per spec (input doc ids are global and increase with the segments) and
/// merges them on this thread, in spec order, with the deleted docs of each spec filtered out.
pub(super) fn merge(specs: &[SegSpec]) -> Merged {
    let (schema, fields) = schema();
    let index = Index::create_in_ram(schema);
    let mut writer: IndexWriter = index.writer_for_tests().unwrap();
    writer.set_merge_policy(Box::new(NoMergePolicy));
    let mut texts = Vec::new();
    for spec in specs {
        for text in &spec.docs {
            let id = texts.len() as u64;
            let mut doc = TantivyDocument::default();
            doc.add_text(fields.basic, text);
            doc.add_text(fields.freqs, text);
            doc.add_text(fields.pos, text);
            doc.add_u64(fields.id, id);
            writer.add_document(doc).unwrap();
            texts.push(text.clone());
        }
        writer.commit().unwrap();
    }
    // The segment list is in no promised order: order it by its first doc id.
    let reader = index.reader().unwrap();
    let searcher = reader.searcher();
    let mut ordered: Vec<(u64, usize)> = searcher
        .segment_readers()
        .iter()
        .enumerate()
        .map(|(ord, segment_reader)| {
            let store = segment_reader.get_store_reader(1).unwrap();
            let doc: TantivyDocument = store.get(0).unwrap();
            (first_id(&doc, fields.id), ord)
        })
        .collect();
    ordered.sort();
    let segments_all = index.searchable_segments().unwrap();
    let segment_ids: Vec<_> = searcher
        .segment_readers()
        .iter()
        .map(|segment_reader| segment_reader.segment_id())
        .collect();
    let mut segments = Vec::new();
    let mut filters = Vec::new();
    let mut alive_ids = Vec::new();
    let mut next_id = 0u64;
    for (spec, (_, ord)) in specs.iter().zip(&ordered) {
        let segment = segments_all
            .iter()
            .find(|segment| segment.id() == segment_ids[*ord])
            .unwrap()
            .clone();
        segments.push(segment);
        let num_docs = spec.docs.len() as u32;
        filters.push(Some(AliveBitSet::for_test_from_deleted_docs(
            &spec.deleted,
            num_docs,
        )));
        for local in 0..num_docs {
            if !spec.deleted.contains(&local) {
                alive_ids.push(next_id + local as u64);
            }
        }
        next_id += num_docs as u64;
    }
    take_block_remap_calls();
    let merged = merge_filtered_segments(
        &segments,
        IndexSettings::default(),
        filters,
        RamDirectory::create(),
    )
    .unwrap();
    let block_calls = take_block_remap_calls();
    Merged {
        index: merged,
        fields,
        block_calls,
        alive_ids,
        texts,
    }
}

fn first_id(doc: &TantivyDocument, id: Field) -> u64 {
    use crate::schema::document::Value;
    doc.get_first(id).unwrap().as_u64().unwrap()
}

/// The distinct words of the inputs.
fn words(texts: &[String]) -> Vec<&str> {
    let mut all: Vec<&str> = texts.iter().flat_map(|t| t.split(' ')).collect();
    all.sort_unstable();
    all.dedup();
    all
}

/// Checks the merged index against the alive input docs: the stored id of each merged doc,
/// and, for each word and each field, the doc ids, and for the `freqs` field the term
/// frequencies and for the `pos` field the positions.
///
/// Returns the number of (word, doc) pairs checked.
pub(super) fn check(merged: &Merged) -> usize {
    let reader = merged.index.reader().unwrap();
    let searcher: Searcher = reader.searcher();
    assert_eq!(searcher.segment_readers().len(), 1);
    let segment_reader = &searcher.segment_readers()[0];
    assert_eq!(segment_reader.num_docs() as usize, merged.alive_ids.len());
    let store = segment_reader.get_store_reader(1).unwrap();
    for (merged_doc, &id) in merged.alive_ids.iter().enumerate() {
        let doc: TantivyDocument = store.get(merged_doc as u32).unwrap();
        assert_eq!(
            first_id(&doc, merged.fields.id),
            id,
            "stored id of merged doc {merged_doc}"
        );
    }
    // word -> [(merged doc, positions)]
    let mut expected: BTreeMap<&str, Vec<(u32, Vec<u32>)>> = BTreeMap::new();
    for (merged_doc, &id) in merged.alive_ids.iter().enumerate() {
        let text = &merged.texts[id as usize];
        let mut per_word: BTreeMap<&str, Vec<u32>> = BTreeMap::new();
        for (position, word) in text.split(' ').enumerate() {
            per_word.entry(word).or_default().push(position as u32);
        }
        for (word, positions) in per_word {
            expected
                .entry(word)
                .or_default()
                .push((merged_doc as u32, positions));
        }
    }
    let mut checked = 0;
    for word in words(&merged.texts) {
        let want = expected.get(word).cloned().unwrap_or_default();
        for (field, option) in [
            (merged.fields.basic, IndexRecordOption::Basic),
            (merged.fields.freqs, IndexRecordOption::WithFreqs),
            (merged.fields.pos, IndexRecordOption::WithFreqsAndPositions),
        ] {
            let inverted = segment_reader.inverted_index(field).unwrap();
            let term = Term::from_field_text(field, word);
            let postings = inverted.read_postings(&term, option).unwrap();
            let Some(mut postings) = postings else {
                assert!(want.is_empty(), "word {word:?} is missing");
                continue;
            };
            let mut got_docs = Vec::new();
            let mut positions = Vec::new();
            let mut doc = postings.doc();
            while doc != TERMINATED {
                got_docs.push(doc);
                if field == merged.fields.pos {
                    postings.positions(&mut positions);
                    let at = got_docs.len() - 1;
                    assert_eq!(
                        &positions, &want[at].1,
                        "positions of {word:?} in merged doc {doc}"
                    );
                } else if field == merged.fields.freqs {
                    let at = got_docs.len() - 1;
                    assert_eq!(
                        postings.term_freq() as usize,
                        want[at].1.len(),
                        "term freq of {word:?} in merged doc {doc}"
                    );
                }
                doc = postings.advance();
            }
            let want_docs: Vec<u32> = want.iter().map(|(doc, _)| *doc).collect();
            assert_eq!(got_docs, want_docs, "docs of {word:?} in field {field:?}");
            checked += got_docs.len();
        }
    }
    checked
}

/// A doc of `n` words, chosen by `pick(i)` from `vocab`.
pub(super) fn doc_of(n: usize, vocab: &[&str], pick: impl Fn(usize) -> usize) -> String {
    (0..n)
        .map(|i| vocab[pick(i) % vocab.len()])
        .collect::<Vec<_>>()
        .join(" ")
}
