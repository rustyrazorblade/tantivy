use std::cmp::Ordering;

use crate::postings::TermInfo;
use crate::termdict::TermStreamer;

/// Number of leading key bytes that a heap item keeps inline.
const PREFIX_LEN: usize = 8;

/// The heap entry of one input segment: the first `PREFIX_LEN` bytes of the segment's current
/// key (big endian, padded with zeros), the key length, and the segment ordinal.  The streamer
/// itself stays in `TermMerger::streamers`, so a sift moves 16 bytes.
#[derive(Clone, Copy)]
struct HeapItem {
    prefix: u64,
    key_len: u32,
    segment_ord: u32,
}

impl HeapItem {
    fn new(key: &[u8], segment_ord: usize) -> HeapItem {
        let mut prefix = [0u8; PREFIX_LEN];
        let len = key.len().min(PREFIX_LEN);
        prefix[..len].copy_from_slice(&key[..len]);
        HeapItem {
            prefix: u64::from_be_bytes(prefix),
            key_len: key.len().min(u32::MAX as usize) as u32,
            segment_ord: segment_ord as u32,
        }
    }
}

/// Orders by key, then by segment ordinal.  The full keys are read only when the prefixes are
/// equal and one key is longer than the prefix.  Two keys of at most `PREFIX_LEN` bytes with
/// equal zero-padded prefixes differ only in their length, and the shorter one is first.
fn compare_items(streamers: &[TermStreamer<'_>], a: &HeapItem, b: &HeapItem) -> Ordering {
    a.prefix
        .cmp(&b.prefix)
        .then_with(|| {
            if a.key_len as usize <= PREFIX_LEN && b.key_len as usize <= PREFIX_LEN {
                a.key_len.cmp(&b.key_len)
            } else {
                let key_a = streamers[a.segment_ord as usize].key();
                let key_b = streamers[b.segment_ord as usize].key();
                key_a.cmp(key_b)
            }
        })
        .then_with(|| a.segment_ord.cmp(&b.segment_ord))
}

/// A binary min-heap of `HeapItem`, ordered by `compare_items`.  The order needs the streamers,
/// so each operation takes the comparison.
#[derive(Default)]
struct ItemHeap {
    items: Vec<HeapItem>,
}

impl ItemHeap {
    fn top(&self) -> Option<HeapItem> {
        self.items.first().copied()
    }

    /// Restores the heap order below `pos`, which may hold a larger item than its children.
    fn sift_down<F: Fn(&HeapItem, &HeapItem) -> Ordering>(&mut self, mut pos: usize, cmp: F) {
        let len = self.items.len();
        let item = self.items[pos];
        loop {
            let mut child = 2 * pos + 1;
            if child >= len {
                break;
            }
            if child + 1 < len && cmp(&self.items[child + 1], &self.items[child]).is_lt() {
                child += 1;
            }
            if cmp(&self.items[child], &item).is_ge() {
                break;
            }
            self.items[pos] = self.items[child];
            pos = child;
        }
        self.items[pos] = item;
    }

    /// Builds the heap from the items that were pushed unordered.
    fn heapify<F: Fn(&HeapItem, &HeapItem) -> Ordering>(&mut self, cmp: F) {
        for pos in (0..self.items.len() / 2).rev() {
            self.sift_down(pos, &cmp);
        }
    }

    /// Replaces the top item and sifts it down: one sift, no pop and no push.
    fn replace_top<F: Fn(&HeapItem, &HeapItem) -> Ordering>(&mut self, item: HeapItem, cmp: F) {
        self.items[0] = item;
        self.sift_down(0, cmp);
    }

    fn pop_top<F: Fn(&HeapItem, &HeapItem) -> Ordering>(&mut self, cmp: F) {
        self.items.swap_remove(0);
        if !self.items.is_empty() {
            self.sift_down(0, cmp);
        }
    }
}

/// Given a list of sorted term streams,
/// returns an iterator over sorted unique terms.
///
/// The item yield is actually a pair with
/// - the term
/// - a slice with the ordinal of the segments containing the terms.
pub struct TermMerger<'a> {
    streamers: Vec<TermStreamer<'a>>,
    heap: ItemHeap,
    initialized: bool,
    /// The current term.
    key: Vec<u8>,
    /// The segment ordinals and the term infos of the current term, in segment order.
    current: Vec<(usize, TermInfo)>,
}

impl<'a> TermMerger<'a> {
    /// Stream of merged term dictionary
    pub fn new(streams: Vec<TermStreamer<'a>>) -> TermMerger<'a> {
        TermMerger {
            streamers: streams,
            heap: ItemHeap::default(),
            initialized: false,
            key: Vec::new(),
            current: Vec::new(),
        }
    }

    /// Reads the first term of each stream and builds the heap.
    fn initialize(&mut self) {
        self.initialized = true;
        for (segment_ord, streamer) in self.streamers.iter_mut().enumerate() {
            if streamer.advance() {
                self.heap.items.push(HeapItem::new(streamer.key(), segment_ord));
            }
        }
        let streamers = &self.streamers;
        self.heap.heapify(|a, b| compare_items(streamers, a, b));
    }

    /// Advance the term iterator to the next term.
    /// Returns true if there is indeed another term
    /// False if there is none.
    pub fn advance(&mut self) -> bool {
        if !self.initialized {
            self.initialize();
        }
        self.current.clear();
        let Some(top) = self.heap.top() else {
            return false;
        };
        self.key.clear();
        self.key.extend_from_slice(self.streamers[top.segment_ord as usize].key());
        // The streamers that hold the current term are at the top of the heap, in segment order.
        // Each one steps to its next term, which is larger, and sifts down in place.
        while let Some(top) = self.heap.top() {
            let segment_ord = top.segment_ord as usize;
            let streamer = &mut self.streamers[segment_ord];
            if streamer.key() != self.key.as_slice() {
                break;
            }
            self.current.push((segment_ord, streamer.value().clone()));
            let next = streamer.advance().then(|| HeapItem::new(streamer.key(), segment_ord));
            let streamers = &self.streamers;
            let cmp = |a: &HeapItem, b: &HeapItem| compare_items(streamers, a, b);
            match next {
                Some(item) => self.heap.replace_top(item, cmp),
                None => self.heap.pop_top(cmp),
            }
        }
        true
    }

    /// Returns the current term.
    ///
    /// This method may be called
    /// if and only if advance() has been called before
    /// and "true" was returned.
    pub fn key(&self) -> &[u8] {
        &self.key
    }

    /// Returns the sorted list of segment ordinals
    /// that include the current term.
    ///
    /// This method may be called
    /// if and only if advance() has been called before
    /// and "true" was returned.
    pub fn current_segment_ords_and_term_infos<'b: 'a>(
        &'b self,
    ) -> impl 'b + Iterator<Item = (usize, TermInfo)> {
        self.current.iter().cloned()
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;
    use std::path::PathBuf;

    use proptest::prelude::*;

    use super::TermMerger;
    use crate::directory::{Directory, RamDirectory, TerminatingWrite};
    use crate::postings::TermInfo;
    use crate::termdict::{TermDictionary, TermDictionaryBuilder};

    type Segments = Vec<Vec<Vec<u8>>>;
    type Merged = Vec<(Vec<u8>, Vec<(usize, TermInfo)>)>;

    /// The term info of the `index`-th key of segment `segment_ord`.  It names both, so a merge
    /// that pairs a term info with the wrong segment or the wrong term shows.  The ranges are
    /// contiguous, as the term info blocks of the sstable need.
    fn term_info(segment_ord: usize, index: usize) -> TermInfo {
        let width = segment_ord + 1;
        TermInfo {
            doc_freq: (segment_ord * 1_000 + index) as u32,
            postings_range: index * width..(index + 1) * width,
            positions_range: index * width * 2..(index + 1) * width * 2,
        }
    }

    fn build_dictionaries(segments: &Segments) -> Vec<TermDictionary> {
        let directory = RamDirectory::create();
        segments
            .iter()
            .enumerate()
            .map(|(segment_ord, keys)| {
                let path = PathBuf::from(format!("termdict-{segment_ord}"));
                let write = directory.open_write(&path).unwrap();
                let mut builder = TermDictionaryBuilder::create(write).unwrap();
                for (index, key) in keys.iter().enumerate() {
                    builder.insert(key, &term_info(segment_ord, index)).unwrap();
                }
                builder.finish().unwrap().terminate().unwrap();
                TermDictionary::open(directory.open_read(&path).unwrap()).unwrap()
            })
            .collect()
    }

    /// The oracle: a sorted map from term to the segments that hold it, in segment order.
    fn model(segments: &Segments) -> Merged {
        let mut terms: BTreeMap<Vec<u8>, Vec<(usize, TermInfo)>> = BTreeMap::new();
        for (segment_ord, keys) in segments.iter().enumerate() {
            for (index, key) in keys.iter().enumerate() {
                terms.entry(key.clone()).or_default().push((segment_ord, term_info(segment_ord, index)));
            }
        }
        terms.into_iter().collect()
    }

    fn merge(segments: &Segments) -> Merged {
        let dictionaries = build_dictionaries(segments);
        let streams = dictionaries.iter().map(|dict| dict.stream().unwrap()).collect();
        let mut merger = TermMerger::new(streams);
        let mut merged = Vec::new();
        while merger.advance() {
            let segments: Vec<_> = merger.current_segment_ords_and_term_infos().collect();
            merged.push((merger.key().to_vec(), segments));
        }
        assert!(!merger.advance(), "advance() after the end stays at the end");
        merged
    }

    fn sorted_unique(mut keys: Vec<Vec<u8>>) -> Vec<Vec<u8>> {
        keys.sort();
        keys.dedup();
        keys
    }

    /// Keys from a small alphabet, with or without a shared 12-byte prefix, 0 to 20 bytes
    /// after it.  Keys of 0 to 9 bytes, of exactly 8 and of more than 8, and keys that differ
    /// only by trailing zero bytes all occur.
    fn key_strategy() -> impl Strategy<Value = Vec<u8>> {
        let tail = proptest::collection::vec(prop::sample::select(vec![0u8, 1, 0xff, b'a', b'b']), 0..20);
        (prop::bool::weighted(0.3), tail).prop_map(|(shared, tail)| {
            let mut key = if shared { b"commonprefix".to_vec() } else { Vec::new() };
            key.extend(tail);
            key
        })
    }

    fn segments_strategy(max_segments: usize) -> impl Strategy<Value = Segments> {
        let segment = proptest::collection::vec(key_strategy(), 0..24).prop_map(sorted_unique);
        proptest::collection::vec(segment, 0..max_segments)
    }

    proptest! {
        /// The merge equals a sorted map of the inputs: the same terms in the same order, each
        /// with its segments in segment order and each segment's own term info.
        #[test]
        fn merger_matches_model(segments in segments_strategy(40)) {
            prop_assert_eq!(merge(&segments), model(&segments));
        }

        /// The same with a heap of more than 100 streams, which is deeper than 6 levels.
        #[test]
        fn merger_matches_model_many_segments(segments in segments_strategy(300)) {
            prop_assert_eq!(merge(&segments), model(&segments));
        }
    }

    fn keys(strs: &[&str]) -> Vec<Vec<u8>> {
        strs.iter().map(|s| s.as_bytes().to_vec()).collect()
    }

    /// One row per class of input that the generator might reach only by luck.
    #[test]
    fn merger_cases() {
        let long_shared = |tail: &str| format!("a-long-shared-prefix-of-32-bytes:{tail}");
        let cases: Vec<(&str, Segments)> = vec![
            ("no segments", vec![]),
            ("only empty segments", vec![vec![], vec![], vec![]]),
            ("empty segments between full ones", vec![keys(&["a", "c"]), vec![], keys(&["b", "c"]), vec![]]),
            ("one segment", vec![keys(&["a", "b", "c"])]),
            ("the empty key", vec![keys(&["", "a"]), keys(&[""]), keys(&["", "b"])]),
            (
                "keys of the prefix length and one byte either side",
                vec![
                    keys(&["abcdefg", "abcdefgh", "abcdefghi"]),
                    keys(&["abcdefgh", "abcdefghi", "abcdefghj"]),
                ],
            ),
            (
                "keys that differ only after the prefix",
                vec![
                    keys(&[&long_shared("a"), &long_shared("c")]),
                    keys(&[&long_shared("b"), &long_shared("c")]),
                    keys(&[&long_shared("a"), &long_shared("b")]),
                ],
            ),
            (
                "a key that is a prefix of another",
                vec![keys(&["abcdefghij", "abcdefghijk"]), keys(&["abcdefgh", "abcdefghij"]), keys(&["abc"])],
            ),
            (
                "keys that differ by trailing zero bytes",
                vec![
                    vec![b"ab".to_vec(), b"ab\0".to_vec(), b"ab\0\0".to_vec()],
                    vec![b"ab".to_vec(), b"ab\0\0".to_vec()],
                    vec![b"ab\0".to_vec()],
                ],
            ),
            ("all segments hold the same terms", (0..40).map(|_| keys(&["x", "y", "z"])).collect()),
            ("disjoint segments in reverse order", (0..20).rev().map(|i| vec![vec![i as u8]]).collect()),
        ];
        for (name, segments) in cases {
            assert_eq!(merge(&segments), model(&segments), "case: {name}");
        }
    }

    /// For one term in n segments, the segments come in ascending order, for each n around the
    /// heap's shape (a leaf, a full level, a deep heap), whether the term is short or long.
    #[test]
    fn segment_order_on_ties() {
        for n in [1usize, 2, 3, 4, 7, 8, 15, 16, 63, 64, 300] {
            for term in ["t", "a-term-longer-than-the-8-byte-prefix"] {
                let segments: Segments = (0..n).map(|_| keys(&[term])).collect();
                let merged = merge(&segments);
                assert_eq!(merged.len(), 1);
                let ords: Vec<usize> = merged[0].1.iter().map(|(ord, _)| *ord).collect();
                assert_eq!(ords, (0..n).collect::<Vec<_>>(), "n={n} term={term}");
            }
        }
    }
}
