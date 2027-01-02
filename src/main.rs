use std::{collections::HashSet, error::Error, fs, io, path::Path};

use crate::tokenizer::Tokenizer;

pub mod extractor;
pub mod tokenizer;

const VOCAB_SIZE: usize = 2048;

pub fn write_ids(path: impl AsRef<Path>, ids: &[u32]) -> io::Result<()> {
    let mut out = Vec::with_capacity(ids.len() * 2);
    for &id in ids {
        let id = u16::try_from(id)
            .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "token id exceeds u16"))?;
        out.extend_from_slice(&id.to_le_bytes());
    }
    fs::write(path, out)
}

pub fn read_ids(path: impl AsRef<Path>) -> io::Result<Vec<u32>> {
    let data = fs::read(path)?;
    let (ids, tail) = data.as_chunks::<2>();
    if !tail.is_empty() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "odd file length",
        ));
    }
    Ok(ids
        .iter()
        .map(|&b| u32::from(u16::from_le_bytes(b)))
        .collect())
}

fn main() -> Result<(), Box<dyn Error>> {
    // --------------- first stage, extract all the subs text -----------------
    // use std::env;
    // use std::fs;
    // use std::path::Path;
    // let root = env::args().nth(1).unwrap_or_else(|| ".".into());
    // let mut files = Vec::new();
    // extractor::find_ass(Path::new(&root), &mut files)?;
    // files.sort();
    // // println!("{:#?}", files);
    //
    // let (mut train, mut val, mut all) = (Vec::new(), Vec::new(), Vec::new());
    // for (i, file) in files.into_iter().enumerate() {
    //     let ep = extractor::parse_episode(file)?;
    //     if ep.lines.is_empty() {
    //         eprintln!("AAAAAAAA no dialogue in {}", ep.source.display());
    //         continue;
    //     }
    //     let doc = ep
    //         .lines
    //         .iter()
    //         .map(|l| l.text.as_str())
    //         .collect::<Vec<_>>()
    //         .join("\n");
    //
    //     all.push(doc.clone());
    //     if i % 10 == 0 {
    //         val.push(doc)
    //     } else {
    //         train.push(doc)
    //     }
    // }
    //
    // fs::write("train.txt", train.join("\n\n"))?;
    // fs::write("val.txt", val.join("\n\n"))?;
    // fs::write("all.txt", all.join("\n\n"))?;
    // println!(
    //     "train: {} episodes, val: {} episodes, all: {} episodes",
    //     train.len(),
    //     val.len(),
    //     all.len(),
    // );
    //

    // --------------- Stage 2, train the tokenizer on the text ---------------

    let train = std::fs::read_to_string("train.txt")?;
    // let val = std::fs::read_to_string("val.txt")?;

    let mut words = tokenizer::count_words(&train);
    let mut t = Tokenizer::new();
    t.train(&mut words, VOCAB_SIZE);

    t.save("tokenizer.bin")?;

    let loaded = Tokenizer::load("tokenizer.bin")?;
    if loaded.vocab != t.vocab || loaded.merges != t.merges {
        return Err("this tokenizer is not the same trained one".into());
    }
    let t = loaded;

    println!("encode(\"\\n\\n\") = {:?}", t.encode("\n\n"));

    let unique: HashSet<&[u8]> = t.vocab.iter().map(Vec::as_slice).collect();
    println!("dupes tokens: {}", t.vocab.len() - unique.len());

    println!(
        "merged tokens that arent valid UTF-8 alone: {}",
        t.vocab
            .iter()
            .filter(|v| std::str::from_utf8(v).is_err())
            .count()
    );

    println!(
        "first 30 merges: {:?}",
        t.vocab[256..256 + 30]
            .iter()
            .map(|v| String::from_utf8_lossy(v).into_owned())
            .collect::<Vec<_>>()
    );
    println!(
        "last 30 merges: {:?}",
        t.vocab[t.vocab.len() - 30..]
            .iter()
            .map(|v| String::from_utf8_lossy(v).into_owned())
            .collect::<Vec<_>>()
    );

    Ok(())
}
