//! Variable-order Markov chain over interned tokens; a port of the former
//! pure-Python `markovbot.markov.chain.MarkovChain` with the same model:
//!
//! Contexts of order 1..max_order are casefolded token-id tuples with
//! frequency-weighted successors (original casing). Generation picks the
//! order by Witten-Bell interpolation - the longest matched context is
//! kept with probability n/(n+d), otherwise it backs off one order - and a
//! small novelty chance swaps a near-deterministic choice for a
//! lower-order context that actually branches. Candidates that replay a
//! training message (a long enough contiguous canonical token run) are
//! rejected.
//!
//! Storage is CSR: a context-key -> index hash map plus flat successor
//! arrays, built by sorting (context, successor) pairs once.

use std::sync::{Arc, OnceLock, RwLock};

use rustc_hash::{FxHashMap, FxHashSet, FxHasher};
use std::hash::Hasher;

use crate::rng::Rng;
use crate::text::{casefold, normalize, strip_edge_punct, Tokenizer};
use crate::vocab::{Vocab, EOS, NONE};

pub const MAX_ORDER_LIMIT: usize = 6;
const PAD: u32 = u32::MAX - 2;
const SEP: u32 = u32::MAX - 3;
const DETERMINISTIC_SHARE: f64 = 0.9;

type Key = [u32; MAX_ORDER_LIMIT];

#[inline]
fn key_of(folded: &[u32]) -> Key {
    let mut key = [PAD; MAX_ORDER_LIMIT];
    key[MAX_ORDER_LIMIT - folded.len()..].copy_from_slice(folded);
    key
}

pub struct GenerateParams {
    pub min_length: usize,
    pub max_length: usize,
    pub max_tokens: usize,
    pub attempts: usize,
    pub overlap_ratio: f64,
    pub overlap_cap: usize,
}

pub struct Chain {
    vocab: Arc<RwLock<Vocab>>,
    tokenizer: Arc<Tokenizer>,
    min_order: usize,
    max_order: usize,
    novelty: f64,
    index: FxHashMap<Key, u32>,
    keys: Vec<Key>,
    offsets: Vec<u32>,
    successors: Vec<u32>,
    counts: Vec<u32>,
    occurrences: Vec<u32>,
    deterministic: Vec<bool>,
    starts: Vec<u32>,
    canonical: Vec<u32>,
    gram_index: OnceLock<Vec<(u64, u32)>>,
    messages: usize,
}

/// Collects messages (as original-case token ids) into a chain.
pub struct ChainBuilder {
    min_order: usize,
    max_order: usize,
    index: FxHashMap<Key, u32>,
    keys: Vec<Key>,
    pairs: Vec<u64>,
    starts: Vec<u32>,
    canonical: Vec<u32>,
    folded: Vec<u32>,
    messages: usize,
}

impl ChainBuilder {
    pub fn new(min_order: usize, max_order: usize) -> Result<Self, String> {
        if min_order < 1 || max_order < min_order || max_order > MAX_ORDER_LIMIT {
            return Err(format!(
                "Require 1 <= min_order <= max_order <= {MAX_ORDER_LIMIT}."
            ));
        }
        Ok(ChainBuilder {
            min_order,
            max_order,
            index: FxHashMap::default(),
            keys: Vec::new(),
            pairs: Vec::new(),
            starts: Vec::new(),
            canonical: Vec::new(),
            folded: Vec::new(),
            messages: 0,
        })
    }

    pub fn add(&mut self, vocab: &Vocab, tokens: &[u32]) {
        let total = tokens.len();
        if total <= self.min_order {
            return;
        }
        self.messages += 1;
        self.folded.clear();
        self.folded.extend(tokens.iter().map(|&id| vocab.fold(id)));
        self.starts.extend_from_slice(&tokens[..self.min_order]);

        let before = self.canonical.len();
        self.canonical.extend(
            self.folded
                .iter()
                .map(|&fid| vocab.canon_of_folded(fid))
                .filter(|&cid| cid != NONE),
        );
        if self.canonical.len() > before {
            self.canonical.push(SEP);
        }

        for position in 1..=total {
            let successor = if position < total { tokens[position] } else { EOS };
            let start = position.saturating_sub(self.max_order);
            for context_start in start..position {
                let key = key_of(&self.folded[context_start..position]);
                let next = self.keys.len() as u32;
                let index = *self.index.entry(key).or_insert(next);
                if index == next {
                    self.keys.push(key);
                }
                self.pairs.push(((index as u64) << 32) | successor as u64);
            }
        }
    }

    pub fn finish(
        mut self,
        vocab: Arc<RwLock<Vocab>>,
        tokenizer: Arc<Tokenizer>,
        novelty: f64,
    ) -> Chain {
        self.pairs.sort_unstable();
        let contexts = self.keys.len();
        let mut offsets = Vec::with_capacity(contexts + 1);
        let mut successors = Vec::new();
        let mut counts: Vec<u32> = Vec::new();
        let mut occurrences = vec![0u32; contexts];
        let mut deterministic = vec![false; contexts];

        let mut cursor = 0usize;
        for context in 0..contexts as u64 {
            offsets.push(successors.len() as u32);
            let mut total = 0u32;
            let mut top = 0u32;
            while cursor < self.pairs.len() && self.pairs[cursor] >> 32 == context {
                let successor = self.pairs[cursor] as u32;
                let mut count = 0u32;
                while cursor < self.pairs.len() && self.pairs[cursor] == (context << 32 | successor as u64) {
                    count += 1;
                    cursor += 1;
                }
                successors.push(successor);
                counts.push(count);
                total += count;
                top = top.max(count);
            }
            occurrences[context as usize] = total;
            deterministic[context as usize] = top as f64 / total as f64 >= DETERMINISTIC_SHARE;
        }
        offsets.push(successors.len() as u32);
        drop(self.pairs);

        successors.shrink_to_fit();
        counts.shrink_to_fit();
        self.index.shrink_to_fit();
        self.keys.shrink_to_fit();
        self.canonical.shrink_to_fit();
        self.starts.shrink_to_fit();

        Chain {
            vocab,
            tokenizer,
            min_order: self.min_order,
            max_order: self.max_order,
            novelty,
            index: self.index,
            keys: self.keys,
            offsets,
            successors,
            counts,
            occurrences,
            deterministic,
            starts: self.starts,
            canonical: self.canonical,
            gram_index: OnceLock::new(),
            messages: self.messages,
        }
    }
}

/// A generated token: an interned id, or a seed word absent from the
/// vocabulary (kept as text, never matches a context).
enum Tok {
    Id(u32),
    Seed(usize),
}

impl Chain {
    pub fn vocab_handle(&self) -> &Arc<RwLock<Vocab>> {
        &self.vocab
    }

    pub fn contexts(&self) -> usize {
        self.keys.len()
    }

    pub fn messages(&self) -> usize {
        self.messages
    }

    pub fn min_order(&self) -> usize {
        self.min_order
    }

    pub fn max_order(&self) -> usize {
        self.max_order
    }

    #[inline]
    fn succ_range(&self, context: u32) -> std::ops::Range<usize> {
        self.offsets[context as usize] as usize..self.offsets[context as usize + 1] as usize
    }

    /// Weighted-sample a successor; None means nothing eligible here.
    fn sample(&self, context: u32, exclude_eos: bool, rng: &mut Rng) -> Option<u32> {
        let range = self.succ_range(context);
        if range.len() == 1 {
            let token = self.successors[range.start];
            return if token == EOS && exclude_eos { None } else { Some(token) };
        }
        let mut total = 0u64;
        for i in range.clone() {
            if exclude_eos && self.successors[i] == EOS {
                continue;
            }
            total += self.counts[i] as u64;
        }
        if total == 0 {
            return None;
        }
        let mut pick = rng.below(total);
        for i in range {
            if exclude_eos && self.successors[i] == EOS {
                continue;
            }
            let count = self.counts[i] as u64;
            if pick < count {
                return Some(self.successors[i]);
            }
            pick -= count;
        }
        None
    }

    /// Next token for a folded sequence, or None if the message ends.
    fn next_token(
        &self,
        folded: &[u32],
        avoid_eos: bool,
        rng: &mut Rng,
        max_order: usize,
        hits: &mut Vec<u32>,
    ) -> Option<u32> {
        if folded.is_empty() {
            return None;
        }
        let order_cap = self.max_order.min(max_order);
        let window = &folded[folded.len().saturating_sub(order_cap)..];
        let lowest = if folded.len() < self.min_order { 1 } else { self.min_order };
        let length = window.len();

        hits.clear();
        if length >= lowest {
            for order in (lowest..=length).rev() {
                let suffix = &window[length - order..];
                if suffix.contains(&NONE) {
                    continue;
                }
                if let Some(&context) = self.index.get(&key_of(suffix)) {
                    hits.push(context);
                }
            }
        }
        if hits.is_empty() {
            return None;
        }

        let mut chosen = hits.len() - 1;
        for (index, &context) in hits[..hits.len() - 1].iter().enumerate() {
            let occurrences = self.occurrences[context as usize] as f64;
            let distinct = self.succ_range(context).len() as f64;
            if rng.random() * (occurrences + distinct) < occurrences {
                chosen = index;
                break;
            }
        }

        if chosen + 1 < hits.len()
            && rng.random() < self.novelty
            && self.deterministic[hits[chosen] as usize]
        {
            if let Some(index) =
                (chosen + 1..hits.len()).find(|&index| !self.deterministic[hits[index] as usize])
            {
                chosen = index;
            }
        }

        let order = std::iter::once(chosen)
            .chain(0..chosen)
            .chain(chosen + 1..hits.len());
        for index in order {
            if let Some(token) = self.sample(hits[index], avoid_eos, rng) {
                return if token == EOS { None } else { Some(token) };
            }
        }
        None
    }

    fn gram_k(&self) -> usize {
        self.min_order + 2
    }

    fn gram_hash(ids: &[u32]) -> u64 {
        let mut hasher = FxHasher::default();
        for &id in ids {
            hasher.write_u32(id);
        }
        hasher.finish()
    }

    fn gram_index(&self) -> &Vec<(u64, u32)> {
        self.gram_index.get_or_init(|| {
            let k = self.gram_k();
            let mut index = Vec::with_capacity(self.canonical.len());
            if self.canonical.len() >= k {
                for start in 0..=self.canonical.len() - k {
                    let gram = &self.canonical[start..start + k];
                    if gram.contains(&SEP) {
                        continue;
                    }
                    index.push((Self::gram_hash(gram), start as u32));
                }
            }
            index.sort_unstable();
            index
        })
    }

    fn contains_gram(&self, gram: &[u32]) -> bool {
        if gram.contains(&NONE) {
            return false;
        }
        let k = self.gram_k();
        if gram.len() < k {
            return self
                .canonical
                .windows(gram.len())
                .any(|window| window == gram);
        }
        let index = self.gram_index();
        let hash = Self::gram_hash(&gram[..k]);
        let first = index.partition_point(|&(h, _)| h < hash);
        for &(h, start) in &index[first..] {
            if h != hash {
                break;
            }
            let start = start as usize;
            let end = start + gram.len();
            if end <= self.canonical.len() && &self.canonical[start..end] == gram {
                return true;
            }
        }
        false
    }

    /// Canonical ids of a text (casefolded, edge punctuation stripped,
    /// empties dropped); unknown tokens map to NONE.
    fn canonical_of(&self, vocab: &Vocab, text: &str) -> Vec<u32> {
        let mut out = Vec::new();
        self.tokenizer.for_each(text, |token| {
            let folded = casefold(token);
            let fid = vocab.lookup(&folded);
            let cid = if fid != NONE {
                vocab.canon_of_folded(fid)
            } else {
                let stripped = strip_edge_punct(&folded);
                if stripped.is_empty() {
                    return;
                }
                vocab.lookup(&stripped)
            };
            if fid != NONE && cid == NONE {
                return; // all punctuation
            }
            out.push(cid);
        });
        out
    }

    /// True if `text` substantially replays a training message: any
    /// contiguous canonical token run of about `ratio` of the text
    /// (capped at `cap`, never shorter than `max_order + 2`, clamped to
    /// the text length) occurs inside one training message.
    pub fn overlaps_corpus(
        &self,
        vocab: &Vocab,
        text: &str,
        max_order: usize,
        ratio: f64,
        cap: usize,
    ) -> bool {
        let canonical = self.canonical_of(vocab, text);
        if canonical.is_empty() {
            return false;
        }
        let ratio_len = (ratio * canonical.len() as f64).ceil() as usize;
        let gram_length = cap.min(ratio_len).max(max_order + 2).min(canonical.len());
        canonical
            .windows(gram_length)
            .any(|gram| self.contains_gram(gram))
    }

    pub fn generate(
        &self,
        seed: Option<&[String]>,
        params: &GenerateParams,
        rng: &mut Rng,
    ) -> Option<String> {
        let vocab = self.vocab.read().unwrap();
        let seed_text = seed.map(|words| words.join(" "));
        let seed_folded: Vec<u32> = seed
            .map(|words| words.iter().map(|w| vocab.lookup(&casefold(w))).collect())
            .unwrap_or_default();
        let display = |tok: &Tok| -> &str {
            match *tok {
                Tok::Id(id) => vocab.str(id),
                Tok::Seed(i) => seed.map(|words| words[i].as_str()).unwrap_or(""),
            }
        };

        let mut best: Option<String> = None;
        let mut hits = Vec::with_capacity(MAX_ORDER_LIMIT);
        let mut tokens: Vec<Tok> = Vec::new();
        let mut folded: Vec<u32> = Vec::new();

        for max_order in (self.min_order..=self.max_order).rev() {
            for _ in 0..params.attempts {
                tokens.clear();
                folded.clear();
                match seed {
                    Some(words) => {
                        tokens.extend((0..words.len()).map(Tok::Seed));
                        folded.extend_from_slice(&seed_folded);
                    }
                    None => {
                        let starts = self.starts.len() / self.min_order;
                        if starts == 0 {
                            return best;
                        }
                        let pick = rng.below(starts as u64) as usize * self.min_order;
                        for &id in &self.starts[pick..pick + self.min_order] {
                            tokens.push(Tok::Id(id));
                            folded.push(vocab.fold(id));
                        }
                    }
                }
                if tokens.is_empty() {
                    return best;
                }

                let mut text_len: usize = tokens.iter().map(|t| display(t).chars().count()).sum::<usize>()
                    + tokens.len()
                    - 1;
                for _ in 0..params.max_tokens {
                    let next = self.next_token(
                        &folded,
                        text_len < params.min_length,
                        rng,
                        max_order,
                        &mut hits,
                    );
                    let Some(id) = next else { break };
                    tokens.push(Tok::Id(id));
                    folded.push(vocab.fold(id));
                    text_len += 1 + vocab.str(id).chars().count();
                    if text_len >= params.max_length {
                        break;
                    }
                    if text_len >= params.min_length && vocab.sentence_end(id) {
                        break;
                    }
                }

                let joined: Vec<&str> = tokens.iter().map(&display).collect();
                let mut text = normalize(&joined.join(" "));
                if let Some((cut, _)) = text.char_indices().nth(params.max_length) {
                    text.truncate(cut);
                }
                if text.is_empty() || Some(&text) == seed_text.as_ref() {
                    continue;
                }
                if self.overlaps_corpus(&vocab, &text, max_order, params.overlap_ratio, params.overlap_cap) {
                    continue;
                }
                let chars = text.chars().count();
                if chars >= params.min_length {
                    return Some(text);
                }
                if best.as_ref().is_none_or(|b| chars > b.chars().count()) {
                    best = Some(text);
                }
            }
        }
        best
    }

    /// Successors of a context given as casefolded words (for checks).
    pub fn successors_of(&self, context: &[String]) -> Option<Vec<(String, u32)>> {
        let vocab = self.vocab.read().unwrap();
        if context.is_empty() || context.len() > MAX_ORDER_LIMIT {
            return None;
        }
        let ids: Vec<u32> = context.iter().map(|w| vocab.lookup(w)).collect();
        if ids.contains(&NONE) {
            return None;
        }
        let &index = self.index.get(&key_of(&ids))?;
        Some(
            self.succ_range(index)
                .map(|i| (vocab.str(self.successors[i]).to_owned(), self.counts[i]))
                .collect(),
        )
    }

    /// The n most frequent contexts (all orders) with occurrence counts,
    /// optionally only those with a token containing `needle`, never
    /// those made of stopwords only. Ties keep first-seen order.
    pub fn top_ngrams(
        &self,
        n: usize,
        needle: Option<&str>,
        stopwords: &FxHashSet<String>,
    ) -> Vec<(String, u32)> {
        let vocab = self.vocab.read().unwrap();
        let needle = needle.map(casefold);
        let mut stop_ids: FxHashSet<u32> = FxHashSet::default();
        for word in stopwords {
            let id = vocab.lookup(&casefold(word));
            if id != NONE {
                stop_ids.insert(id);
            }
        }
        let mut needle_hits: FxHashMap<u32, bool> = FxHashMap::default();

        let mut candidates: Vec<(u32, u32)> = Vec::new();
        for (context, key) in self.keys.iter().enumerate() {
            let ids: Vec<u32> = key.iter().copied().filter(|&id| id != PAD).collect();
            if let Some(needle) = &needle {
                let matched = ids.iter().any(|&id| {
                    *needle_hits
                        .entry(id)
                        .or_insert_with(|| vocab.str(id).contains(needle.as_str()))
                });
                if !matched {
                    continue;
                }
            }
            if ids.iter().all(|id| stop_ids.contains(id)) {
                continue;
            }
            candidates.push((self.occurrences[context], context as u32));
        }
        let take = n.min(candidates.len());
        if take == 0 {
            return Vec::new();
        }
        let order = |a: &(u32, u32), b: &(u32, u32)| b.0.cmp(&a.0).then(a.1.cmp(&b.1));
        if take < candidates.len() {
            candidates.select_nth_unstable_by(take - 1, order);
            candidates.truncate(take);
        }
        candidates.sort_unstable_by(order);
        candidates
            .into_iter()
            .map(|(count, context)| {
                let words: Vec<&str> = self.keys[context as usize]
                    .iter()
                    .filter(|&&id| id != PAD)
                    .map(|&id| vocab.str(id))
                    .collect();
                (words.join(" "), count)
            })
            .collect()
    }
}
