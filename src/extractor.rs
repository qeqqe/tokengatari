//! NOTE: this is specifically for the .ass files of monogatari series.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::{fs, io};

pub struct Line {
    pub start_ms: u32,
    pub text: String,
}

pub struct Episode {
    pub source: PathBuf,
    pub lines: Vec<Line>,
}

/// 'H:MM:SS.cc' -> ms
fn parse_time(t: &str) -> Option<u32> {
    let mut p = t.split(':');
    let h: u32 = p.next()?.parse().ok()?;
    let m: u32 = p.next()?.parse().ok()?;
    let (s, cs) = p.next()?.split_once('.')?;
    let s: u32 = s.parse().ok()?;
    let cs: u32 = cs.parse().ok()?;
    Some((h * 3600 + m * 60 + s) * 1000 + cs * 10)
}

/// rm every {...} block
fn strip_blocks(mut s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut drawing = false;
    while let Some(open) = s.find('{') {
        let Some(len) = s[open..].find('}') else {
            break;
        };
        if !drawing {
            out.push_str(&s[..open]);
        }
        for tag in s[open + 1..open + len].split('\\') {
            // \pos and \pbo fail the number parse, so only \p<N> matches
            if let Some(Ok(n)) = tag.strip_prefix('p').map(|n| n.trim().parse::<u32>()) {
                drawing = n > 0;
            }
        }
        s = &s[open + len + 1..];
    }
    if !drawing {
        out.push_str(s);
    }
    out
}

/// rm stupid line breaks and whitespace
fn clean_text(raw: &str) -> String {
    strip_blocks(raw)
        .replace("\\N", " ")
        .replace("\\n", " ")
        .replace("\\h", " ")
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
}

fn parse_line(row: &str) -> Option<Line> {
    let fields: Vec<&str> = row.strip_prefix("Dialogue:")?.splitn(10, ',').collect();
    if fields.len() != 10 || fields[3].trim() != "Default" {
        return None;
    }
    let start_ms = parse_time(fields[1].trim())?;
    let text = clean_text(fields[9]);
    (!text.is_empty()).then_some(Line { start_ms, text })
}

pub fn parse_episode(source: PathBuf) -> io::Result<Episode> {
    let raw = fs::read_to_string(&source)
        .map_err(|e| io::Error::new(e.kind(), format!("{}: {e}", source.display())))?;
    let mut lines: Vec<Line> = raw.lines().filter_map(parse_line).collect();
    lines.sort_by_key(|l| l.start_ms);
    let mut last = HashMap::new();
    lines.retain(|l| {
        last.insert(l.text.clone(), l.start_ms)
            .is_none_or(|prev| l.start_ms - prev > 100)
    });
    Ok(Episode { source, lines })
}

// hehe
pub fn find_ass(dir: &Path, out: &mut Vec<PathBuf>) -> io::Result<()> {
    for entry in fs::read_dir(dir)? {
        let path = entry?.path();
        if path.is_dir() {
            find_ass(&path, out)?;
        } else if path.extension().is_some_and(|e| e == "ass") {
            out.push(path);
        }
    }
    Ok(())
}
