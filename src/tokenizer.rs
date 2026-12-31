//! This will be a Byte-level BPE tokenizer. ig?
//! https://sebastianraschka.com/blog/2025/bpe-from-scratch.html
#![allow(unused, clippy::new_without_default)]

use std::cmp::Reverse;
use std::collections::{BTreeSet, HashMap};

type Pair = (u32, u32);

struct PairQueue {
    freq: HashMap<Pair, u64>,
    order: BTreeSet<(u64, Reverse<Pair>)>,
}

impl PairQueue {
    fn add(&mut self, pair: Pair, delta: i64) {
        let old = self.freq.get(&pair).copied().unwrap_or(0);
        let new = old.checked_add_signed(delta).expect("ferq out of range");

        self.order.remove(&(old, Reverse(pair)));

        if new == 0 {
            self.freq.remove(&pair);
        } else {
            self.freq.insert(pair, new);
            self.order.insert((new, Reverse(pair)));
        }
    }

    fn peek(&self) -> Option<(Pair, u64)> {
        self.order.last().map(|&(f, Reverse(pair))| (pair, f))
    }

    fn pop(&mut self) -> Option<(Pair, u64)> {
        let (f, Reverse(pair)) = self.order.pop_last()?;
        self.freq.remove(&pair);
        Some((pair, f))
    }
}

impl From<HashMap<Pair, u64>> for PairQueue {
    fn from(freq: HashMap<Pair, u64>) -> Self {
        let order = freq.iter().map(|(&p, &f)| (f, Reverse(p))).collect();
        Self { freq, order }
    }
}

pub struct Tokenizer {
    pub merges: HashMap<Pair, u32>,
    pub vocab: Vec<Vec<u8>>,
}

//           token id, freq
type Word = (Vec<u32>, u32);

impl Tokenizer {
    pub fn new() -> Self {
        Self {
            merges: HashMap::new(),
            vocab: (0..=255).map(|b| vec![b]).collect(),
        }
    }

    /// idk how intense the computation will be so i'll go with
    /// 2048 hyperparameter, i.e. 2048 - 256 = 1792 = `vocab_size`
    pub fn train(&mut self, words: &mut [Word], vocab_size: usize) {
        let mut pair_counts = HashMap::<(u32, u32), u64>::new();

        for (tokens, count) in words.iter() {
            for &[first, second] in tokens.array_windows() {
                *pair_counts.entry((first, second)).or_insert(0) += u64::from(*count);
            }
        }

        let mut queue = PairQueue::from(pair_counts);

        while self.vocab.len() < vocab_size {
            if let Some((pair, len)) = queue.peek() {
                let next_id = self.vocab.len() as u32;

                self.merges.insert(pair, next_id);
                let bytes = [
                    self.vocab[pair.0 as usize].as_slice(),
                    self.vocab[pair.1 as usize].as_slice(),
                ]
                .concat();

                self.vocab.push(bytes);

                // Now that we have a new token, we need to remove all the
                // previously formed tokens that had part of this current token
                for (tokens, count) in words.iter_mut() {
                    if !tokens.array_windows().any(|&[a, b]| (a, b) == pair) {
                        continue;
                    }

                    let count = i64::from(*count);

                    // remove the old pairs count
                    for &[a, b] in tokens.array_windows() {
                        queue.add((a, b), -count);
                    }

                    Self::merge(tokens, pair, next_id);

                    // add the count back
                    for &[a, b] in tokens.array_windows() {
                        queue.add((a, b), count);
                    }
                }
                debug_assert!(!queue.freq.contains_key(&pair));
            } else {
                break;
            }
        }
    }

    pub fn encode(&self, text: &str) -> Vec<u32> {
        todo!()
    }

    pub fn decode(&self, ids: &[u32]) -> Vec<u8> {
        todo!()
    }

    // reminds me of a leetcode question
    fn merge(ids: &mut Vec<u32>, pair: Pair, new_id: u32) {
        let mut read = 0;
        let mut write = 0;

        while read < ids.len() {
            if read + 1 < ids.len() && (ids[read], ids[read + 1]) == pair {
                ids[write] = new_id;
                read += 2;
            } else {
                ids[write] = ids[read];
                read += 1;
            }
            write += 1;
        }

        ids.truncate(write);
    }
}
