//! Text helpers that must agree exactly with the Python side:
//! `normalize`/`usable` mirror `markovbot.util`, `casefold` mirrors
//! `str.casefold()`, and whitespace follows `str.isspace()` (the `\s` of
//! Python's `re` for str patterns).

use std::sync::OnceLock;

use crate::unicode_tables::{CASEFOLD, WHITESPACE};

pub const COMMAND_PREFIXES: [char; 8] = ['!', '?', '-', '+', '#', '$', '%', '&'];

/// `^\p{P}+|\p{P}+$` from the Python chain, applied with `re.sub`.
fn edge_punct() -> &'static regex::Regex {
    static RE: OnceLock<regex::Regex> = OnceLock::new();
    RE.get_or_init(|| regex::Regex::new(r"^\p{P}+|\p{P}+$").unwrap())
}

#[inline]
pub fn py_isspace(c: char) -> bool {
    let cp = c as u32;
    if cp < 0x80 {
        return matches!(cp, 0x09..=0x0d | 0x1c..=0x20);
    }
    WHITESPACE.binary_search(&cp).is_ok()
}

/// `re.sub(r"\s{2,}", " ", text).strip()`.
pub fn normalize(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut run_start: Option<usize> = None;
    let mut run_len = 0usize;
    for (index, c) in text.char_indices() {
        if py_isspace(c) {
            if run_start.is_none() {
                run_start = Some(index);
            }
            run_len += 1;
            continue;
        }
        if let Some(start) = run_start.take() {
            if run_len >= 2 {
                out.push(' ');
            } else {
                out.push_str(&text[start..index]);
            }
            run_len = 0;
        }
        out.push(c);
    }
    if let Some(start) = run_start {
        if run_len >= 2 {
            out.push(' ');
        } else {
            out.push_str(&text[start..]);
        }
    }
    out.trim_matches(py_isspace).to_owned()
}

fn looks_like_command(text: &str) -> bool {
    let first_word = text.split(' ').next().unwrap_or("");
    let mut chars = text.chars();
    match chars.next() {
        Some(first) if COMMAND_PREFIXES.contains(&first) => first_word.chars().count() > 1,
        _ => false,
    }
}

/// `markovbot.util.usable`: the normalized text, or None for links,
/// code blocks, commands and messages of two words or fewer.
pub fn usable(content: &str) -> Option<String> {
    if content.contains("https://") || content.contains("http://") || content.contains("```") {
        return None;
    }
    let normalized = normalize(content);
    if normalized.is_empty() || normalized.split(' ').nth(2).is_none() {
        return None;
    }
    if looks_like_command(&normalized) {
        return None;
    }
    Some(normalized)
}

/// `str.casefold()`.
pub fn casefold(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for c in text.chars() {
        let cp = c as u32;
        if cp < 0x80 {
            out.push(c.to_ascii_lowercase());
            continue;
        }
        match CASEFOLD.binary_search_by_key(&cp, |&(key, _)| key) {
            Ok(index) => out.push_str(CASEFOLD[index].1),
            Err(_) => out.push(c),
        }
    }
    out
}

/// The Python chain's `_EDGE_PUNCT.sub("", token)`.
pub fn strip_edge_punct(token: &str) -> String {
    edge_punct().replace_all(token, "").into_owned()
}

/// Whether ``token`` is ``word`` with letters drawn out ("hiii" for
/// "hi", "yeees" for "yes"); both casefolded. A letter counts as drawn
/// out when it repeats three or more times, or is the word's last one:
/// a doubled letter inside a word often spells another word ("loose"
/// for "lose"). Digits never stretch.
pub fn is_stretched(token: &str, word: &str) -> bool {
    fn run(chars: &mut std::iter::Peekable<std::str::Chars>) -> Option<(char, usize)> {
        let c = chars.next()?;
        let mut length = 1;
        while chars.next_if_eq(&c).is_some() {
            length += 1;
        }
        Some((c, length))
    }
    if token.len() <= word.len() {
        return false;
    }
    let (mut token, mut word) = (token.chars().peekable(), word.chars().peekable());
    loop {
        match (run(&mut token), run(&mut word)) {
            (None, None) => return true,
            (Some((t, t_length)), Some((w, w_length))) if t == w => {
                let drawn_out = t.is_alphabetic()
                    && t_length > w_length
                    && (t_length >= 3 || word.peek().is_none());
                if t_length != w_length && !drawn_out {
                    return false;
                }
            }
            _ => return false,
        }
    }
}

pub const DEFAULT_TOKEN_PATTERN: &str = r"(?![\p{Z}\p{C}])[\p{L}\p{M}\p{S}\p{N}\p{P}]+";

/// `regex.findall(pattern, text)` without capture groups.
pub enum Tokenizer {
    Plain(regex::Regex),
    Fancy(fancy_regex::Regex),
}

impl Tokenizer {
    pub fn new(pattern: Option<&str>) -> Result<Self, String> {
        let pattern = pattern.unwrap_or(DEFAULT_TOKEN_PATTERN);
        if pattern == DEFAULT_TOKEN_PATTERN {
            // The lookahead in the default pattern is redundant (its
            // class is disjoint from Z and C), so the linear-time engine
            // gives identical matches.
            let plain = regex::Regex::new(r"[\p{L}\p{M}\p{S}\p{N}\p{P}]+")
                .map_err(|err| err.to_string())?;
            return Ok(Tokenizer::Plain(plain));
        }
        if let Ok(plain) = regex::Regex::new(pattern) {
            return Ok(Tokenizer::Plain(plain));
        }
        fancy_regex::Regex::new(pattern)
            .map(Tokenizer::Fancy)
            .map_err(|err| format!("invalid TOKENIZER_PATTERN {pattern:?}: {err}"))
    }

    pub fn for_each<'t>(&self, text: &'t str, mut emit: impl FnMut(&'t str)) {
        match self {
            Tokenizer::Plain(re) => {
                for found in re.find_iter(text) {
                    emit(found.as_str());
                }
            }
            Tokenizer::Fancy(re) => {
                for found in re.find_iter(text).flatten() {
                    emit(found.as_str());
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalize_matches_python() {
        assert_eq!(normalize("  a  b\nc\n\nd  "), "a b\nc d");
        assert_eq!(normalize("\u{3000}x\u{3000}"), "x");
        assert_eq!(normalize("a\u{1c}\u{1c}b"), "a b");
    }

    #[test]
    fn usable_matches_python() {
        assert_eq!(usable("one two"), None);
        assert_eq!(usable("one two three").as_deref(), Some("one two three"));
        assert_eq!(usable("!cmd two three"), None);
        assert_eq!(usable("! two three").as_deref(), Some("! two three"));
        assert_eq!(usable("see https://x y z"), None);
        assert_eq!(usable("a\n\nb\n\nc").as_deref(), Some("a b c"));
    }

    #[test]
    fn casefold_full() {
        assert_eq!(casefold("Straße"), "strasse");
        assert_eq!(casefold("İSTANBUL"), "i\u{307}stanbul");
    }

    #[test]
    fn stretched_spellings() {
        for (token, word) in [("hii", "hi"), ("hiiii", "hi"), ("hhhiii", "hi"), ("yeees", "yes"), ("hiii", "hii")] {
            assert!(is_stretched(token, word), "{token} / {word}");
        }
        for (token, word) in [
            ("hi", "hi"),
            ("hi", "hii"),
            ("his", "hi"),
            ("ohi", "hi"),
            ("loose", "lose"),
            ("1000", "10"),
        ] {
            assert!(!is_stretched(token, word), "{token} / {word}");
        }
    }

    #[test]
    fn edge_strip() {
        assert_eq!(strip_edge_punct("..a.b.."), "a.b");
        assert_eq!(strip_edge_punct("..."), "");
    }
}
