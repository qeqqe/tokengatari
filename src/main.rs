use std::env;
use std::error::Error;
use std::fs;
use std::path::Path;

pub mod extractor;
pub mod tokenizer;

fn main() -> Result<(), Box<dyn Error>> {
    let root = env::args().nth(1).unwrap_or_else(|| ".".into());
    let mut files = Vec::new();
    extractor::find_ass(Path::new(&root), &mut files)?;
    files.sort();
    // println!("{:#?}", files);

    let (mut train, mut val) = (Vec::new(), Vec::new());
    for (i, file) in files.into_iter().enumerate() {
        let ep = extractor::parse_episode(file)?;
        if ep.lines.is_empty() {
            eprintln!("AAAAAAAA no dialogue in {}", ep.source.display());
            continue;
        }
        let doc = ep
            .lines
            .iter()
            .map(|l| l.text.as_str())
            .collect::<Vec<_>>()
            .join("\n");
        if i % 10 == 0 {
            val.push(doc)
        } else {
            train.push(doc)
        }
    }

    fs::write("train.txt", train.join("\n\n"))?;
    fs::write("val.txt", val.join("\n\n"))?;
    println!(
        "train: {} episodes, val: {} episodes",
        train.len(),
        val.len()
    );
    Ok(())
}
