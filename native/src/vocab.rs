//! Token interning. Every distinct token string gets a u32 id; each id
//! also knows its casefolded id, and each folded id its canonical
//! (edge-punctuation-stripped) id, so chains work on integers only.

use rustc_hash::FxHashMap;

use crate::text::{casefold, strip_edge_punct};

/// End of message. Never produced by the tokenizer (it is a control char).
pub const EOS: u32 = 0;
/// A token absent from the vocabulary; never part of any context.
pub const NONE: u32 = u32::MAX;
const UNSET: u32 = u32::MAX - 1;

pub struct Vocab {
    map: FxHashMap<Box<str>, u32>,
    strs: Vec<Box<str>>,
    fold: Vec<u32>,
    canon: Vec<u32>,
    sentence_end: Vec<bool>,
}

impl Default for Vocab {
    fn default() -> Self {
        Self::new()
    }
}

impl Vocab {
    pub fn new() -> Self {
        let mut vocab = Vocab {
            map: FxHashMap::default(),
            strs: Vec::new(),
            fold: Vec::new(),
            canon: Vec::new(),
            sentence_end: Vec::new(),
        };
        let eos = vocab.raw_intern("\x00");
        debug_assert_eq!(eos, EOS);
        vocab.fold[EOS as usize] = EOS;
        vocab.canon[EOS as usize] = NONE;
        vocab
    }

    pub fn len(&self) -> usize {
        self.strs.len()
    }

    pub fn is_empty(&self) -> bool {
        self.strs.is_empty()
    }

    fn raw_intern(&mut self, token: &str) -> u32 {
        if let Some(&id) = self.map.get(token) {
            return id;
        }
        let id = self.strs.len() as u32;
        let boxed: Box<str> = token.into();
        self.map.insert(boxed.clone(), id);
        self.sentence_end
            .push(token.ends_with('.') || token.ends_with('!') || token.ends_with('?'));
        self.strs.push(boxed);
        self.fold.push(UNSET);
        self.canon.push(UNSET);
        id
    }

    /// Intern a token as it appears in text; returns its id, with the
    /// folded and canonical ids computed.
    pub fn intern(&mut self, token: &str) -> u32 {
        let id = self.raw_intern(token);
        if self.fold[id as usize] == UNSET {
            let folded = casefold(token);
            let fid = self.raw_intern(&folded);
            self.fold[id as usize] = fid;
            if self.fold[fid as usize] == UNSET {
                // casefold is idempotent, so a folded token is its own fold.
                self.fold[fid as usize] = fid;
            }
            if self.canon[fid as usize] == UNSET {
                let stripped = strip_edge_punct(&folded);
                let cid = if stripped.is_empty() {
                    NONE
                } else {
                    // A stripped folded token is already folded and
                    // stripped, so it is its own fold and canonical form.
                    let cid = self.raw_intern(&stripped);
                    if self.fold[cid as usize] == UNSET {
                        self.fold[cid as usize] = cid;
                    }
                    if self.canon[cid as usize] == UNSET {
                        self.canon[cid as usize] = cid;
                    }
                    cid
                };
                self.canon[fid as usize] = cid;
            }
        }
        id
    }

    #[inline]
    pub fn lookup(&self, token: &str) -> u32 {
        self.map.get(token).copied().unwrap_or(NONE)
    }

    #[inline]
    pub fn fold(&self, id: u32) -> u32 {
        self.fold[id as usize]
    }

    #[inline]
    pub fn canon_of_folded(&self, fid: u32) -> u32 {
        self.canon[fid as usize]
    }

    #[inline]
    pub fn str(&self, id: u32) -> &str {
        &self.strs[id as usize]
    }

    #[inline]
    pub fn sentence_end(&self, id: u32) -> bool {
        self.sentence_end[id as usize]
    }
}
