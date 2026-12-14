//! A pre-tokenized message store. Rows are appended in the order the
//! Python mirror assigns them, so a row number is the mirror's index;
//! unusable messages are kept as empty rows to preserve alignment. An
//! edited message is re-tokenized into fresh space and its row repointed
//! (the old tokens become garbage; edits are rare).
//!
//! Unusable messages (too short, links, commands) also get their words
//! in a second, aligned store (``extra``), which only word search reads:
//! chains and word statistics never see them.

use std::sync::{Arc, RwLock};

use crate::chain::{Chain, ChainBuilder};
use crate::text::{normalize, usable, Tokenizer};
use crate::vocab::Vocab;

pub struct Corpus {
    pub vocab: Arc<RwLock<Vocab>>,
    pub tokenizer: Arc<Tokenizer>,
    rows: RwLock<Rows>,
    extra: RwLock<Rows>,
}

/// Tokens of a batch: usable rows' tokens, unusable rows' words, and the
/// per-row lengths and usable flags.
struct Tokenized {
    tokens: Vec<u32>,
    lengths: Vec<u32>,
    extra_tokens: Vec<u32>,
    extra_lengths: Vec<u32>,
    flags: Vec<bool>,
}

#[derive(Default)]
struct Rows {
    starts: Vec<u64>,
    lens: Vec<u32>,
    tokens: Vec<u32>,
}

impl Rows {
    #[inline]
    fn get(&self, row: usize) -> &[u32] {
        let start = self.starts[row] as usize;
        &self.tokens[start..start + self.lens[row] as usize]
    }
}

impl Corpus {
    pub fn new(pattern: Option<&str>) -> Result<Self, String> {
        Ok(Corpus {
            vocab: Arc::new(RwLock::new(Vocab::new())),
            tokenizer: Arc::new(Tokenizer::new(pattern)?),
            rows: RwLock::new(Rows::default()),
            extra: RwLock::new(Rows::default()),
        })
    }

    pub fn len(&self) -> usize {
        self.rows.read().unwrap().lens.len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn token_count(&self) -> usize {
        self.rows.read().unwrap().tokens.len()
    }

    pub fn vocab_len(&self) -> usize {
        self.vocab.read().unwrap().len()
    }

    fn tokenize_all(&self, contents: &[String]) -> Tokenized {
        let mut out = Tokenized {
            tokens: Vec::new(),
            lengths: Vec::with_capacity(contents.len()),
            extra_tokens: Vec::new(),
            extra_lengths: Vec::with_capacity(contents.len()),
            flags: Vec::with_capacity(contents.len()),
        };
        let mut vocab = self.vocab.write().unwrap();
        for content in contents {
            let before = out.tokens.len();
            let extra_before = out.extra_tokens.len();
            match usable(content) {
                Some(text) => {
                    self.tokenizer
                        .for_each(&text, |token| out.tokens.push(vocab.intern(token)));
                    out.flags.push(true);
                }
                None => {
                    let text = normalize(content);
                    self.tokenizer
                        .for_each(&text, |token| out.extra_tokens.push(vocab.intern(token)));
                    out.flags.push(false);
                }
            }
            out.lengths.push((out.tokens.len() - before) as u32);
            out.extra_lengths
                .push((out.extra_tokens.len() - extra_before) as u32);
        }
        out
    }

    fn append(rows: &mut Rows, tokens: &[u32], lengths: &[u32]) {
        let mut start = rows.tokens.len() as u64;
        rows.tokens.extend_from_slice(tokens);
        for &length in lengths {
            rows.starts.push(start);
            rows.lens.push(length);
            start += length as u64;
        }
    }

    fn repoint(rows: &mut Rows, row_ids: &[u32], tokens: &[u32], lengths: &[u32]) {
        let mut start = rows.tokens.len() as u64;
        rows.tokens.extend_from_slice(tokens);
        for (&row, &length) in row_ids.iter().zip(lengths) {
            rows.starts[row as usize] = start;
            rows.lens[row as usize] = length;
            start += length as u64;
        }
    }

    /// Tokenize `usable(content)` for each message; returns the first new
    /// row number and a flag per message telling whether it is usable.
    pub fn add(&self, contents: &[String]) -> (usize, Vec<bool>) {
        let batch = self.tokenize_all(contents);
        let mut rows = self.rows.write().unwrap();
        let mut extra = self.extra.write().unwrap();
        let first = rows.lens.len();
        Self::append(&mut rows, &batch.tokens, &batch.lengths);
        Self::append(&mut extra, &batch.extra_tokens, &batch.extra_lengths);
        (first, batch.flags)
    }

    /// Re-tokenize existing rows with new contents (message edits);
    /// returns the usable flag per row.
    pub fn replace(&self, row_ids: &[u32], contents: &[String]) -> Result<Vec<bool>, String> {
        if row_ids.len() != contents.len() {
            return Err("rows and contents differ in length".into());
        }
        let batch = self.tokenize_all(contents);
        let mut rows = self.rows.write().unwrap();
        let mut extra = self.extra.write().unwrap();
        let count = rows.lens.len();
        if let Some(&bad) = row_ids.iter().find(|&&r| r as usize >= count) {
            return Err(format!("row {bad} out of range ({count} rows)"));
        }
        Self::repoint(&mut rows, row_ids, &batch.tokens, &batch.lengths);
        Self::repoint(&mut extra, row_ids, &batch.extra_tokens, &batch.extra_lengths);
        Ok(batch.flags)
    }

    /// Token count per row.
    pub fn row_lengths(&self, row_ids: &[u32]) -> Vec<u32> {
        let rows = self.rows.read().unwrap();
        row_ids
            .iter()
            .map(|&r| rows.lens.get(r as usize).copied().unwrap_or(0))
            .collect()
    }

    /// Document frequency of each canonical (casefolded, edge-punctuation
    /// stripped) word over the rows: (word ids, row counts), so one
    /// message repeating a word counts once.
    pub fn word_frequencies(&self, row_ids: &[u32]) -> (Vec<u32>, Vec<u32>) {
        use rustc_hash::FxHashMap;
        let vocab = self.vocab.read().unwrap();
        let rows = self.rows.read().unwrap();
        let mut counts: FxHashMap<u32, u32> = FxHashMap::default();
        let mut seen: Vec<u32> = Vec::new();
        for &row in row_ids {
            if row as usize >= rows.lens.len() {
                continue;
            }
            seen.clear();
            for &id in rows.get(row as usize) {
                let cid = vocab.canon_of_folded(vocab.fold(id));
                if cid != crate::vocab::NONE {
                    seen.push(cid);
                }
            }
            seen.sort_unstable();
            seen.dedup();
            for &cid in &seen {
                *counts.entry(cid).or_insert(0) += 1;
            }
        }
        counts.into_iter().unzip()
    }

    /// Distinct canonical word ids of a text, in first-seen order; words
    /// not in the vocabulary come back as `NONE`.
    pub fn canonical_ids(&self, text: &str) -> Vec<u32> {
        let vocab = self.vocab.read().unwrap();
        let mut out: Vec<u32> = Vec::new();
        self.tokenizer.for_each(text, |token| {
            let folded = crate::text::casefold(token);
            let fid = vocab.lookup(&folded);
            let cid = if fid != crate::vocab::NONE {
                vocab.canon_of_folded(fid)
            } else {
                let stripped = crate::text::strip_edge_punct(&folded);
                if stripped.is_empty() {
                    return;
                }
                let cid = vocab.lookup(&stripped);
                if cid == crate::vocab::NONE {
                    // Unknown word: a stable id outside the vocabulary
                    // range so set comparisons still see it.
                    out.push(crate::vocab::NONE - 4 - (fxhash(&stripped) % 1_000_000) as u32);
                    return;
                }
                cid
            };
            if cid != crate::vocab::NONE && !out.contains(&cid) {
                out.push(cid);
            }
        });
        out
    }

    /// Canonical word ids per row (distinct, first-seen order).
    pub fn row_canonical_ids(&self, row_ids: &[u32]) -> Vec<Vec<u32>> {
        let vocab = self.vocab.read().unwrap();
        let rows = self.rows.read().unwrap();
        row_ids
            .iter()
            .map(|&row| {
                let mut out: Vec<u32> = Vec::new();
                if (row as usize) < rows.lens.len() {
                    for &id in rows.get(row as usize) {
                        let cid = vocab.canon_of_folded(vocab.fold(id));
                        if cid != crate::vocab::NONE && !out.contains(&cid) {
                            out.push(cid);
                        }
                    }
                }
                out
            })
            .collect()
    }

    /// Per row: does any canonical word start with one of the prefixes
    /// (casefolded)? Prefix matching lets suffixed forms count
    /// ("araba" matches "arabada").
    pub fn rows_matching_prefixes(&self, row_ids: &[u32], prefixes: &[String]) -> Vec<bool> {
        let vocab = self.vocab.read().unwrap();
        let rows = self.rows.read().unwrap();
        let prefixes: Vec<String> = prefixes
            .iter()
            .map(|p| crate::text::casefold(p))
            .filter(|p| !p.is_empty())
            .collect();
        let mut cache: rustc_hash::FxHashMap<u32, bool> = rustc_hash::FxHashMap::default();
        row_ids
            .iter()
            .map(|&row| {
                if prefixes.is_empty() || row as usize >= rows.lens.len() {
                    return false;
                }
                rows.get(row as usize).iter().any(|&id| {
                    let cid = vocab.canon_of_folded(vocab.fold(id));
                    if cid == crate::vocab::NONE {
                        return false;
                    }
                    *cache.entry(cid).or_insert_with(|| {
                        let word = vocab.str(cid);
                        prefixes.iter().any(|p| word.starts_with(p.as_str()))
                    })
                })
            })
            .collect()
    }

    /// How well each row matches the query words (casefolded):
    /// 0 - a query word is missing;
    /// 1 - every word occurs, at least one only as part of a word or
    ///     stretched: words of ``affix_min`` or more characters match the
    ///     start or end of a word ("araba" in "arabada"), and any word
    ///     matches its drawn-out spellings ("hi" in "hiii");
    /// 2 - every word occurs as a whole word;
    /// 3 - the row consists of the query words alone.
    pub fn word_match_levels(
        &self,
        row_ids: &[u32],
        words: &[String],
        affix_min: usize,
    ) -> Vec<u8> {
        let vocab = self.vocab.read().unwrap();
        let rows = self.rows.read().unwrap();
        let extra = self.extra.read().unwrap();
        let words: Vec<(String, bool)> = words
            .iter()
            .map(|w| crate::text::strip_edge_punct(&crate::text::casefold(w)))
            .filter(|w| !w.is_empty())
            .map(|w| {
                let affix = w.chars().count() >= affix_min;
                (w, affix)
            })
            .collect();
        if words.is_empty() || words.len() > 64 {
            return vec![0; row_ids.len()];
        }
        let all: u64 = if words.len() == 64 { u64::MAX } else { (1u64 << words.len()) - 1 };
        // Canonical word id -> bitmasks of the query words it matches
        // whole, and whole or loosely.
        let mut cache: rustc_hash::FxHashMap<u32, (u64, u64)> = rustc_hash::FxHashMap::default();
        row_ids
            .iter()
            .map(|&row| {
                if row as usize >= rows.lens.len() {
                    return 0;
                }
                let (mut whole, mut any) = (0u64, 0u64);
                let mut nothing_else = true;
                let tokens = if rows.lens[row as usize] > 0 {
                    rows.get(row as usize)
                } else {
                    extra.get(row as usize)
                };
                for &id in tokens.iter() {
                    let cid = vocab.canon_of_folded(vocab.fold(id));
                    if cid == crate::vocab::NONE {
                        continue;
                    }
                    let (token_whole, token_any) = *cache.entry(cid).or_insert_with(|| {
                        let token = vocab.str(cid);
                        let mut masks = (0u64, 0u64);
                        for (i, (w, affix)) in words.iter().enumerate() {
                            if token == w {
                                masks.0 |= 1 << i;
                                masks.1 |= 1 << i;
                            } else if (*affix
                                && (token.starts_with(w.as_str()) || token.ends_with(w.as_str())))
                                || crate::text::is_stretched(token, w)
                            {
                                masks.1 |= 1 << i;
                            }
                        }
                        masks
                    });
                    whole |= token_whole;
                    any |= token_any;
                    nothing_else &= token_whole != 0;
                }
                if any != all {
                    0
                } else if whole != all {
                    1
                } else if nothing_else {
                    3
                } else {
                    2
                }
            })
            .collect()
    }

    pub fn words(&self, ids: &[u32]) -> Vec<String> {
        let vocab = self.vocab.read().unwrap();
        ids.iter()
            .map(|&id| {
                if (id as usize) < vocab.len() {
                    vocab.str(id).to_owned()
                } else {
                    String::new()
                }
            })
            .collect()
    }

    pub fn build_chain(
        &self,
        row_ids: &[u32],
        min_order: usize,
        max_order: usize,
        novelty: f64,
    ) -> Result<Chain, String> {
        let mut builder = ChainBuilder::new(min_order, max_order)?;
        {
            let vocab = self.vocab.read().unwrap();
            let rows = self.rows.read().unwrap();
            let count = rows.lens.len();
            for &row in row_ids {
                let row = row as usize;
                if row >= count {
                    return Err(format!("row {row} out of range ({count} rows)"));
                }
                builder.add(&vocab, rows.get(row));
            }
        }
        Ok(builder.finish(self.vocab.clone(), self.tokenizer.clone(), novelty))
    }

    /// A chain from ad-hoc texts (already `usable`), sharing this
    /// corpus's vocabulary and tokenizer.
    pub fn chain_from_texts(
        &self,
        texts: &[String],
        min_order: usize,
        max_order: usize,
        novelty: f64,
    ) -> Result<Chain, String> {
        let mut builder = ChainBuilder::new(min_order, max_order)?;
        let mut tokens = Vec::new();
        {
            let mut vocab = self.vocab.write().unwrap();
            for text in texts {
                tokens.clear();
                self.tokenizer
                    .for_each(text, |token| tokens.push(vocab.intern(token)));
                builder.add(&vocab, &tokens);
            }
        }
        Ok(builder.finish(self.vocab.clone(), self.tokenizer.clone(), novelty))
    }
}

fn fxhash(text: &str) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut hasher = rustc_hash::FxHasher::default();
    text.hash(&mut hasher);
    hasher.finish()
}
