use std::error::Error;

use crate::tokenizer::Tokenizer;

pub mod extractor;
pub mod tokenizer;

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

    let text = std::fs::read_to_string("train.txt")?;
    let mut words = tokenizer::count_words(&text);
    let mut t = Tokenizer::new();
    const HYPERPARAMETER: usize = 2048;
    t.train(&mut words, HYPERPARAMETER);

    println!("successfully trained the tokenizer!!");
    debug_assert_eq!(t.vocab.len(), HYPERPARAMETER);
    Ok(())
}
