//! A pre-tokenized message store. Rows are appended in the order the
//! Python mirror assigns them, so a row number is the mirror's index;
//! unusable messages are kept as empty rows to preserve alignment.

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
    offsets: Vec<u64>,
    tokens: Vec<u32>,
}

impl Corpus {
    pub fn new(pattern: Option<&str>) -> Result<Self, String> {
        Ok(Corpus {
            vocab: Arc::new(RwLock::new(Vocab::new())),
            tokenizer: Arc::new(Tokenizer::new(pattern)?),
            rows: RwLock::new(Rows {
                offsets: vec![0],
                tokens: Vec::new(),
            }),
        })
    }

    pub fn len(&self) -> usize {
        self.rows.read().unwrap().offsets.len() - 1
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

    /// Tokenize `usable(content)` for each message; returns the first new
    /// row number and a flag per message telling whether it is usable.
    pub fn add(&self, contents: &[String]) -> (usize, Vec<bool>) {
        let mut new_tokens: Vec<u32> = Vec::new();
        let mut lengths: Vec<u64> = Vec::with_capacity(contents.len());
        let mut flags = Vec::with_capacity(contents.len());
        {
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
                lengths.push((new_tokens.len() - before) as u64);
            }
        }
        let mut rows = self.rows.write().unwrap();
        let first = rows.offsets.len() - 1;
        let mut end = *rows.offsets.last().unwrap();
        rows.tokens.extend_from_slice(&new_tokens);
        for length in lengths {
            end += length;
            rows.offsets.push(end);
        }
        (first, flags)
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
            let count = rows.offsets.len() - 1;
            for &row in row_ids {
                let row = row as usize;
                if row >= count {
                    return Err(format!("row {row} out of range ({count} rows)"));
                }
                let start = rows.offsets[row] as usize;
                let end = rows.offsets[row + 1] as usize;
                builder.add(&vocab, &rows.tokens[start..end]);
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
