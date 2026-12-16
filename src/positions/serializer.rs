use std::io::{self, Write};

use common::{BinarySerializable, CountingWriter, VInt};

use crate::positions::COMPRESSION_BLOCK_SIZE;
use crate::postings::compression::{BlockEncoder, VIntEncoder};

/// The PositionSerializer is in charge of serializing all of the positions
/// of all of the terms of a given field.
///
/// It is valid to call write_position_delta more than once per term.
pub struct PositionSerializer<W: io::Write> {
    block_encoder: BlockEncoder,
    positions_wrt: CountingWriter<W>,
    positions_buffer: Vec<u8>,
    block: [u32; COMPRESSION_BLOCK_SIZE],
    block_len: usize,
    bit_widths: Vec<u8>,
}

impl<W: io::Write> PositionSerializer<W> {
    /// Creates a new PositionSerializer writing into the given positions_wrt.
    pub fn new(positions_wrt: W) -> PositionSerializer<W> {
        PositionSerializer {
            block_encoder: BlockEncoder::new(),
            positions_wrt: CountingWriter::wrap(positions_wrt),
            positions_buffer: Vec::with_capacity(128_000),
            block: [0u32; COMPRESSION_BLOCK_SIZE],
            block_len: 0,
            bit_widths: Vec::new(),
        }
    }

    /// Returns the number of bytes written in the positions write object
    /// at this point.
    /// When called before writing the positions of a term, this value is used as
    /// start offset.
    /// When called after writing the positions of a term, this value is used as
    /// end offset.
    pub fn written_bytes(&self) -> u64 {
        self.positions_wrt.written_bytes()
    }

    fn remaining_block_len(&self) -> usize {
        COMPRESSION_BLOCK_SIZE - self.block_len
    }

    /// Writes all of the given positions delta.
    pub fn write_positions_delta(&mut self, mut positions_delta: &[u32]) {
        while !positions_delta.is_empty() {
            let remaining_block_len = self.remaining_block_len();
            let num_to_write = remaining_block_len.min(positions_delta.len());
            self.block[self.block_len..self.block_len + num_to_write]
                .copy_from_slice(&positions_delta[..num_to_write]);
            self.block_len += num_to_write;
            positions_delta = &positions_delta[num_to_write..];
            if self.remaining_block_len() == 0 {
                self.flush_block();
            }
        }
    }

    fn flush_block(&mut self) {
        // encode the positions in the block
        if self.block_len == 0 {
            return;
        }
        if self.block_len == COMPRESSION_BLOCK_SIZE {
            let (bit_width, block_encoded): (u8, &[u8]) = self
                .block_encoder
                .compress_block_unsorted(&self.block[..], false);
            self.bit_widths.push(bit_width);
            self.positions_buffer.extend(block_encoded);
        } else {
            debug_assert!(self.block_len < COMPRESSION_BLOCK_SIZE);
            let block_vint_encoded = self
                .block_encoder
                .compress_vint_unsorted(&self.block[..self.block_len]);
            self.positions_buffer.extend_from_slice(block_vint_encoded);
        }
        // NEGATIVE CONTROL: the length is not reset after a block is written.
    }

    /// Close the positions for the current term.
    pub fn close_term(&mut self) -> io::Result<()> {
        self.flush_block();
        VInt(self.bit_widths.len() as u64).serialize(&mut self.positions_wrt)?;
        self.positions_wrt.write_all(&self.bit_widths[..])?;
        self.positions_wrt.write_all(&self.positions_buffer)?;
        self.bit_widths.clear();
        self.positions_buffer.clear();
        Ok(())
    }

    /// Close the positions for this term and flushes the data.
    pub fn close(mut self) -> io::Result<()> {
        self.positions_wrt.flush()
    }
}

#[cfg(test)]
mod tests {
    use std::io::Write;
    use std::sync::mpsc;
    use std::thread;
    use std::time::Duration;

    use common::{BinarySerializable, CountingWriter, VInt};
    use proptest::prelude::*;

    use super::PositionSerializer;
    use crate::positions::COMPRESSION_BLOCK_SIZE;
    use crate::postings::compression::{BlockEncoder, VIntEncoder};

    /// The serializer as it was with a growing `Vec<u32>` for the block.
    struct ReferenceSerializer {
        block_encoder: BlockEncoder,
        positions_wrt: CountingWriter<Vec<u8>>,
        positions_buffer: Vec<u8>,
        block: Vec<u32>,
        bit_widths: Vec<u8>,
    }

    impl ReferenceSerializer {
        fn new() -> Self {
            ReferenceSerializer {
                block_encoder: BlockEncoder::new(),
                positions_wrt: CountingWriter::wrap(Vec::new()),
                positions_buffer: Vec::with_capacity(128_000),
                block: Vec::with_capacity(128),
                bit_widths: Vec::new(),
            }
        }

        fn remaining_block_len(&self) -> usize {
            COMPRESSION_BLOCK_SIZE - self.block.len()
        }

        fn write_positions_delta(&mut self, mut positions_delta: &[u32]) {
            while !positions_delta.is_empty() {
                let remaining_block_len = self.remaining_block_len();
                let num_to_write = remaining_block_len.min(positions_delta.len());
                self.block.extend(&positions_delta[..num_to_write]);
                positions_delta = &positions_delta[num_to_write..];
                if self.remaining_block_len() == 0 {
                    self.flush_block();
                }
            }
        }

        fn flush_block(&mut self) {
            if self.block.is_empty() {
                return;
            }
            if self.block.len() == COMPRESSION_BLOCK_SIZE {
                let (bit_width, block_encoded): (u8, &[u8]) = self
                    .block_encoder
                    .compress_block_unsorted(&self.block[..], false);
                self.bit_widths.push(bit_width);
                self.positions_buffer.extend(block_encoded);
            } else {
                let block_vint_encoded = self.block_encoder.compress_vint_unsorted(&self.block[..]);
                self.positions_buffer.extend_from_slice(block_vint_encoded);
            }
            self.block.clear();
        }

        fn close_term(&mut self) {
            self.flush_block();
            VInt(self.bit_widths.len() as u64)
                .serialize(&mut self.positions_wrt)
                .unwrap();
            self.positions_wrt.write_all(&self.bit_widths[..]).unwrap();
            self.positions_wrt
                .write_all(&self.positions_buffer)
                .unwrap();
            self.bit_widths.clear();
            self.positions_buffer.clear();
        }
    }

    /// One term is a list of `write_positions_delta` calls.
    type Term = Vec<Vec<u32>>;

    /// Serializes the terms with the serializer and with the reference, and
    /// returns both outputs and the `written_bytes` after each term.
    fn serialize(terms: &[Term]) -> ((Vec<u8>, Vec<u64>), (Vec<u8>, Vec<u64>)) {
        let mut serializer = PositionSerializer::new(Vec::new());
        let mut reference = ReferenceSerializer::new();
        let mut serializer_offsets = Vec::new();
        let mut reference_offsets = Vec::new();
        for term in terms {
            for delta in term {
                serializer.write_positions_delta(delta);
                reference.write_positions_delta(delta);
            }
            serializer.close_term().unwrap();
            reference.close_term();
            serializer_offsets.push(serializer.written_bytes());
            reference_offsets.push(reference.positions_wrt.written_bytes());
        }
        let serializer_bytes = serializer.positions_wrt.finish();
        let reference_bytes = reference.positions_wrt.finish();
        (
            (serializer_bytes, serializer_offsets),
            (reference_bytes, reference_offsets),
        )
    }

    /// Runs `serialize` on another thread: a block length that is not reset
    /// loops forever, and a test must fail, not hang.
    fn serialize_within_timeout(terms: Vec<Term>) -> ((Vec<u8>, Vec<u64>), (Vec<u8>, Vec<u64>)) {
        let (sender, receiver) = mpsc::channel();
        thread::spawn(move || {
            let _ = sender.send(serialize(&terms));
        });
        receiver
            .recv_timeout(Duration::from_secs(20))
            .expect("the serializer did not return: the block length was not reset")
    }

    fn deltas(len: usize) -> Vec<u32> {
        (0..len as u32).map(|i| (i * 7) % 31 + 1).collect()
    }

    /// Exactly 0, 128 and 129 positions, and the edges around two blocks, in
    /// one call and one by one.
    #[test]
    fn test_block_edges_equal_reference() {
        for len in [0usize, 1, 127, 128, 129, 255, 256, 257, 384, 385] {
            let one_call = vec![vec![deltas(len)]];
            let one_by_one = vec![deltas(len).into_iter().map(|d| vec![d]).collect::<Term>()];
            for terms in [one_call, one_by_one] {
                let (serializer, reference) = serialize_within_timeout(terms);
                assert_eq!(serializer, reference, "{len} positions");
            }
        }
    }

    /// Many terms in a row with sizes around the block edge: the length is
    /// reset by each `close_term`, and by each full block.
    #[test]
    fn test_many_terms_in_a_row_equal_reference() {
        let terms: Vec<Term> = (0..2_000usize)
            .map(|i| vec![deltas([0, 1, 127, 128, 129, 130, 256, 300][i % 8])])
            .collect();
        let (serializer, reference) = serialize_within_timeout(terms);
        assert_eq!(serializer, reference);
    }

    proptest! {
        #[test]
        fn test_random_runs_equal_reference(
            terms in prop::collection::vec(
                prop::collection::vec(
                    prop::collection::vec(
                        prop_oneof![0u32..4, 0u32..1_000_000, 0u32..u32::MAX], 0..300),
                    0..6),
                1..8),
        ) {
            let (serializer, reference) = serialize_within_timeout(terms);
            prop_assert_eq!(serializer, reference);
        }
    }
}
