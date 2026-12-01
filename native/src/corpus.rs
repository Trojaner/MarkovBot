//! A pre-tokenized message store. Rows are appended in the order the
//! Python mirror assigns them, so a row number is the mirror's index;
//! unusable messages are kept as empty rows to preserve alignment. An
//! edited message is re-tokenized into fresh space and its row repointed
//! (the old tokens become garbage; edits are rare).

use std::sync::{Arc, RwLock};

use crate::chain::{Chain, ChainBuilder};
use crate::text::{usable, Tokenizer};
use crate::vocab::Vocab;

pub struct Corpus {
    pub vocab: Arc<RwLock<Vocab>>,
    pub tokenizer: Arc<Tokenizer>,
    rows: RwLock<Rows>,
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

    fn tokenize_all(&self, contents: &[String]) -> (Vec<u32>, Vec<u32>, Vec<bool>) {
        let mut new_tokens: Vec<u32> = Vec::new();
        let mut lengths: Vec<u32> = Vec::with_capacity(contents.len());
        let mut flags = Vec::with_capacity(contents.len());
        let mut vocab = self.vocab.write().unwrap();
        for content in contents {
            let before = new_tokens.len();
            match usable(content) {
                Some(text) => {
                    self.tokenizer
                        .for_each(&text, |token| new_tokens.push(vocab.intern(token)));
                    flags.push(true);
                }
                None => flags.push(false),
            }
            lengths.push((new_tokens.len() - before) as u32);
        }
        (new_tokens, lengths, flags)
    }

    /// Tokenize `usable(content)` for each message; returns the first new
    /// row number and a flag per message telling whether it is usable.
    pub fn add(&self, contents: &[String]) -> (usize, Vec<bool>) {
        let (new_tokens, lengths, flags) = self.tokenize_all(contents);
        let mut rows = self.rows.write().unwrap();
        let first = rows.lens.len();
        let mut start = rows.tokens.len() as u64;
        rows.tokens.extend_from_slice(&new_tokens);
        for length in lengths {
            rows.starts.push(start);
            rows.lens.push(length);
            start += length as u64;
        }
        (first, flags)
    }

    /// Re-tokenize existing rows with new contents (message edits);
    /// returns the usable flag per row.
    pub fn replace(&self, row_ids: &[u32], contents: &[String]) -> Result<Vec<bool>, String> {
        if row_ids.len() != contents.len() {
            return Err("rows and contents differ in length".into());
        }
        let (new_tokens, lengths, flags) = self.tokenize_all(contents);
        let mut rows = self.rows.write().unwrap();
        let count = rows.lens.len();
        if let Some(&bad) = row_ids.iter().find(|&&r| r as usize >= count) {
            return Err(format!("row {bad} out of range ({count} rows)"));
        }
        let mut start = rows.tokens.len() as u64;
        rows.tokens.extend_from_slice(&new_tokens);
        for (&row, length) in row_ids.iter().zip(lengths) {
            rows.starts[row as usize] = start;
            rows.lens[row as usize] = length;
            start += length as u64;
        }
        Ok(flags)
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
