//! This will be a Byte-level BPE tokenizer. ig?
//! https://sebastianraschka.com/blog/2025/bpe-from-scratch.html
#![allow(unused, clippy::new_without_default)]

use std::cmp::Reverse;
use std::collections::{BTreeSet, HashMap};
use std::path::Path;
use std::{fs, io};

const MAGIC: &[u8; 4] = b"BPE1";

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

    // TODO: improve the time complexity.
    // i believe this is O(N^2)? this can defo be optimized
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

    pub fn from_merges(merges: impl IntoIterator<Item = Pair>) -> Option<Self> {
        let mut t = Self::new();
        for pair @ (a, b) in merges {
            if t.merges.contains_key(&pair) {
                return None;
            }
            let left = t.vocab.get(a as usize)?;
            let right = t.vocab.get(b as usize)?;
            let bytes = [left.as_slice(), right.as_slice()].concat();
            let id = t.vocab.len() as u32;
            t.merges.insert(pair, id);
            t.vocab.push(bytes);
        }
        Some(t)
    }

    pub fn save(&self, path: impl AsRef<Path>) -> io::Result<()> {
        let mut ordered: Vec<(u32, Pair)> = self.merges.iter().map(|(&p, &id)| (id, p)).collect();
        ordered.sort_unstable();

        let mut out = MAGIC.to_vec();
        out.extend_from_slice(&(ordered.len() as u32).to_le_bytes());
        for (_, (a, b)) in ordered {
            let a = u16::try_from(a).map_err(|_| bad_file("token id too big for u16"))?;
            let b = u16::try_from(b).map_err(|_| bad_file("token id too big for u16"))?;
            out.extend_from_slice(&a.to_le_bytes());
            out.extend_from_slice(&b.to_le_bytes());
        }
        fs::write(path, out)
    }

    pub fn load(path: impl AsRef<Path>) -> io::Result<Self> {
        let data = fs::read(path)?;
        let (count, body) = data
            .strip_prefix(MAGIC)
            .and_then(|rest| rest.split_first_chunk::<4>())
            .ok_or_else(|| bad_file("bad tokenizer header"))?;

        let (records, tail) = body.as_chunks::<4>();
        if !tail.is_empty() || records.len() != u32::from_le_bytes(*count) as usize {
            return Err(bad_file("merge count mismatch"));
        }

        let merges = records.iter().map(|&[a0, a1, b0, b1]| {
            let a = u16::from_le_bytes([a0, a1]);
            let b = u16::from_le_bytes([b0, b1]);
            (u32::from(a), u32::from(b))
        });
        Self::from_merges(merges).ok_or_else(|| bad_file("corrupt merges"))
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

fn bad_file(msg: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, msg)
}

#[cfg(test)]
mod tests {
    use super::*;

    const DIALOGUE: &str = "Arararagi, did you seriously forget your umbrella again?\n\
    I didn't forget it. I just left it at the cram school on purpose.\n\
    That sounds like the exact same thing, honestly. You're hopeless.\n\n\
    Oshino charged a hundred thousand yen for that oddity, didn't he?\n\
    More like five million for the vampire stuff. Don't remind me.....  \
    My wallet is still recovering.\r\n\tHanekawa said she'd probaly lend you her notes, \
    if you ask nicely. Oh, and don’t touch my stapler.\n\
    100000 yen, 5000000 yen, and one crab. I'm definately going home early today.";

    fn train(text: &str, vocab_size: usize) -> Tokenizer {
        let mut t = Tokenizer::new();
        t.train(&mut count_words(text), vocab_size);
        t
    }

    #[test]
    fn round_trip() {
        assert_eq!(pretokenize(DIALOGUE).collect::<String>(), DIALOGUE);

        let empty = train("", 300);
        assert_eq!(empty.vocab.len(), 256);
        assert!(empty.encode("").is_empty());
        assert!(empty.decode(&[]).is_empty());

        let t = train(DIALOGUE, 320);
        assert_eq!(t.decode(&t.encode(DIALOGUE)), DIALOGUE.as_bytes());
    }

    #[test]
    fn merges_basic() {
        let odd = train("aaa", 257);
        assert_eq!(odd.merges[&(97, 97)], 256);
        assert_eq!(odd.encode("aaa"), [256, 97]);

        assert_eq!(train("aaaa", 257).encode("aaaa"), [256, 256]);
        assert_eq!(train("aaaa", 258).encode("aaaa"), [257]);
        assert_eq!(train("aaaa", 2048).vocab.len(), 258);

        let [a, b, c, d] = [97, 98, 99, 100];
        let t = Tokenizer::from_merges([(b, c), (a, b), (256, d)]).unwrap();
        assert_eq!(t.encode("abcd"), [a, 258]);
    }

    #[test]
    fn encode_matches_train() {
        let mut words = count_words(DIALOGUE);
        let mut t = Tokenizer::new();
        t.train(&mut words, 320);
        for (tokens, _) in &words {
            let chunk = String::from_utf8(t.decode(tokens)).unwrap();
            assert_eq!(&t.encode(&chunk), tokens, "{chunk:?}");
        }
    }

    #[test]
    fn save_and_load() {
        let path = std::env::temp_dir().join(format!("tokengatari-{}.bin", std::process::id()));
        let t = train(DIALOGUE, 320);
        t.save(&path).unwrap();

        let loaded = Tokenizer::load(&path).unwrap();
        assert_eq!(loaded.merges, t.merges);
        assert_eq!(loaded.vocab, t.vocab);

        let raw = fs::read(&path).unwrap();
        let bad_cases = [
            b"nope".as_slice(),
            &raw[..raw.len() - 4],
            &raw[..raw.len() - 1],
            &[&MAGIC[..], &[1, 0, 0, 0, 0, 1, 97, 0]].concat(),
        ];
        for bad in bad_cases {
            fs::write(&path, bad).unwrap();
            assert!(Tokenizer::load(&path).is_err());
        }
        fs::remove_file(path).unwrap();
    }
}
