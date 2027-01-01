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

/// Basically a priority queue so we don't have to linearly check for the max
/// freq element every vocab run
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
pub type Word = (Vec<u32>, u32);

impl Tokenizer {
    pub fn new() -> Self {
        Self {
            merges: HashMap::new(),
            vocab: (0..=255).map(|b| vec![b]).collect(),
        }
    }

    /// idk how intense the computation will be so i'll go with
    /// 2048 hyperparameter, i.e. 2048 - 256 = 1792 = merges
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

    // i believe this is O(N^2)? this can defo improve
    pub fn encode(&self, text: &str) -> Vec<u32> {
        let mut out = Vec::new();
        let mut ids = Vec::new();

        for chunk in pretokenize(text) {
            ids.clear();
            ids.extend(chunk.bytes().map(u32::from));

            while let Some((new_id, pair)) = ids
                .array_windows()
                .filter_map(|&[a, b]| self.merges.get(&(a, b)).map(|&id| (id, (a, b))))
                .min()
            {
                Self::merge(&mut ids, pair, new_id);
            }

            out.extend_from_slice(&ids);
        }
        out
    }
    pub fn decode(&self, ids: &[u32]) -> Vec<u8> {
        let mut decoded_str = Vec::new();

        ids.iter().for_each(|&id| {
            if let Some(token) = self.vocab.get(id as usize) {
                decoded_str.extend_from_slice(token);
            }
        });

        decoded_str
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

pub fn count_words(text: &str) -> Vec<Word> {
    let mut counts = HashMap::<&str, u32>::new();
    for chunk in pretokenize(text) {
        *counts.entry(chunk).or_default() += 1;
    }
    counts
        .into_iter()
        .map(|(w, c)| (w.bytes().map(u32::from).collect(), c))
        .collect()
}

// this will makes sure that "cat" and " cat" are differnet words :3
pub fn pretokenize(mut rest: &str) -> impl Iterator<Item = &str> {
    std::iter::from_fn(move || {
        let mut chars = rest.chars();
        let first = chars.next()?;
        let second = chars.next();

        let end = match (first, second) {
            // for when exactly one space stick to whatever follows it
            (' ', Some(c)) if !c.is_whitespace() => 1 + run_len(&rest[1..], class(c)),
            // contractions: 's 't 're 'll
            ('\'' | '’', Some(c)) if c.is_alphabetic() => {
                let n = first.len_utf8();
                n + run_len(&rest[n..], Class::Letter)
            }
            _ => match class(first) {
                Class::Space => {
                    let run = run_len(rest, Class::Space);
                    // we'll leave the last ' '
                    let word_next = rest[run..].starts_with(|c: char| !c.is_whitespace());
                    if word_next && run > 1 && rest[..run].ends_with(' ') {
                        run - 1
                    } else {
                        run
                    }
                }
                kind => run_len(rest, kind),
            },
        };

        let (chunk, tail) = rest.split_at(end);
        rest = tail;
        Some(chunk)
    })
}

#[derive(PartialEq)]
enum Class {
    Newline,
    Space,
    Letter,
    Digit,
    Punct,
}

fn class(c: char) -> Class {
    match c {
        '\n' | '\r' => Class::Newline,
        c if c.is_whitespace() => Class::Space,
        c if c.is_alphabetic() => Class::Letter,
        c if c.is_numeric() => Class::Digit,
        _ => Class::Punct,
    }
}

fn run_len(s: &str, kind: Class) -> usize {
    s.find(|c| class(c) != kind).unwrap_or(s.len())
}
