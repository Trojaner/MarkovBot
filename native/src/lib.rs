//! Native core of markovbot: a pre-tokenized corpus and variable-order
//! Markov chains over it. All heavy calls detach from the interpreter so
//! they run in worker threads without holding the GIL.

pub mod chain;
pub mod corpus;
pub mod rng;
pub mod text;
pub mod unicode_tables;
pub mod vocab;

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use rustc_hash::FxHashSet;

use crate::chain::GenerateParams;
use crate::rng::Rng;

#[pyclass(name = "Corpus", module = "markovbot._native", frozen)]
struct PyCorpus {
    inner: corpus::Corpus,
}

#[pymethods]
impl PyCorpus {
    #[new]
    #[pyo3(signature = (token_pattern=None))]
    fn new(token_pattern: Option<&str>) -> PyResult<Self> {
        corpus::Corpus::new(token_pattern)
            .map(|inner| PyCorpus { inner })
            .map_err(PyValueError::new_err)
    }

    fn __len__(&self) -> usize {
        self.inner.len()
    }

    #[getter]
    fn token_count(&self) -> usize {
        self.inner.token_count()
    }

    #[getter]
    fn vocab_size(&self) -> usize {
        self.inner.vocab_len()
    }

    /// Append messages as rows; returns (first row number, usable flags).
    fn add(&self, py: Python<'_>, contents: Vec<String>) -> (usize, Vec<bool>) {
        py.detach(|| self.inner.add(&contents))
    }

    /// Re-tokenize rows with edited contents; returns usable flags.
    fn replace(&self, py: Python<'_>, rows: Vec<u32>, contents: Vec<String>) -> PyResult<Vec<bool>> {
        py.detach(|| self.inner.replace(&rows, &contents))
            .map_err(PyValueError::new_err)
    }

    /// Token count per row.
    fn row_lengths(&self, py: Python<'_>, rows: Vec<u32>) -> Vec<u32> {
        py.detach(|| self.inner.row_lengths(&rows))
    }

    /// (word ids, number of rows containing the word) over the rows, for
    /// canonical casefolded words.
    fn word_frequencies(&self, py: Python<'_>, rows: Vec<u32>) -> (Vec<u32>, Vec<u32>) {
        py.detach(|| self.inner.word_frequencies(&rows))
    }

    /// Distinct canonical word ids of a text (unknown words get ids
    /// outside the vocabulary range).
    fn canonical_ids(&self, text: &str) -> Vec<u32> {
        self.inner.canonical_ids(text)
    }

    /// Distinct canonical word ids for each row.
    fn row_canonical_ids(&self, py: Python<'_>, rows: Vec<u32>) -> Vec<Vec<u32>> {
        py.detach(|| self.inner.row_canonical_ids(&rows))
    }

    /// Per row: whether any word starts with one of the prefixes.
    fn rows_matching_prefixes(
        &self,
        py: Python<'_>,
        rows: Vec<u32>,
        prefixes: Vec<String>,
    ) -> Vec<bool> {
        py.detach(|| self.inner.rows_matching_prefixes(&rows, &prefixes))
    }

    /// Per row: 0 when a word is missing, 1 when one only occurs inside
    /// a longer word (``affix_min`` characters or more) or stretched,
    /// 2 when all occur whole, 3 when the row is nothing but the words.
    #[pyo3(signature = (rows, words, affix_min=3))]
    fn word_match_levels(
        &self,
        py: Python<'_>,
        rows: Vec<u32>,
        words: Vec<String>,
        affix_min: usize,
    ) -> Vec<u8> {
        py.detach(|| self.inner.word_match_levels(&rows, &words, affix_min))
    }

    /// Strings for word ids.
    fn words(&self, ids: Vec<u32>) -> Vec<String> {
        self.inner.words(&ids)
    }

    #[pyo3(signature = (rows, min_order=2, max_order=4, novelty=0.15))]
    fn build_chain(
        &self,
        py: Python<'_>,
        rows: Vec<u32>,
        min_order: usize,
        max_order: usize,
        novelty: f64,
    ) -> PyResult<PyChain> {
        py.detach(|| self.inner.build_chain(&rows, min_order, max_order, novelty))
            .map(|inner| PyChain { inner })
            .map_err(PyValueError::new_err)
    }

    #[pyo3(signature = (texts, min_order=2, max_order=4, novelty=0.15))]
    fn chain_from_texts(
        &self,
        py: Python<'_>,
        texts: Vec<String>,
        min_order: usize,
        max_order: usize,
        novelty: f64,
    ) -> PyResult<PyChain> {
        py.detach(|| self.inner.chain_from_texts(&texts, min_order, max_order, novelty))
            .map(|inner| PyChain { inner })
            .map_err(PyValueError::new_err)
    }
}

#[pyclass(name = "Chain", module = "markovbot._native", frozen)]
struct PyChain {
    inner: chain::Chain,
}

#[pymethods]
impl PyChain {
    /// Number of distinct contexts (all orders).
    fn __len__(&self) -> usize {
        self.inner.contexts()
    }

    /// Messages long enough to contribute transitions.
    #[getter]
    fn message_count(&self) -> usize {
        self.inner.messages()
    }

    #[getter]
    fn min_order(&self) -> usize {
        self.inner.min_order()
    }

    #[getter]
    fn max_order(&self) -> usize {
        self.inner.max_order()
    }

    #[pyo3(signature = (
        seed=None,
        *,
        min_length=32,
        max_length=2000,
        max_tokens=400,
        attempts=8,
        overlap_ratio=0.5,
        overlap_cap=15,
        rng_seed=None,
    ))]
    #[allow(clippy::too_many_arguments)]
    fn generate(
        &self,
        py: Python<'_>,
        seed: Option<Vec<String>>,
        min_length: usize,
        max_length: usize,
        max_tokens: usize,
        attempts: usize,
        overlap_ratio: f64,
        overlap_cap: usize,
        rng_seed: Option<u64>,
    ) -> Option<String> {
        let params = GenerateParams {
            min_length,
            max_length,
            max_tokens,
            attempts,
            overlap_ratio,
            overlap_cap,
        };
        py.detach(|| {
            let mut rng = match rng_seed {
                Some(seed) => Rng::seeded(seed),
                None => Rng::from_entropy(),
            };
            self.inner.generate(seed.as_deref(), &params, &mut rng)
        })
    }

    #[pyo3(signature = (text, max_order=None, overlap_ratio=0.5, overlap_cap=15))]
    fn overlaps_corpus(
        &self,
        py: Python<'_>,
        text: &str,
        max_order: Option<usize>,
        overlap_ratio: f64,
        overlap_cap: usize,
    ) -> bool {
        let order = max_order.unwrap_or(self.inner.max_order());
        py.detach(|| {
            let vocab = self.inner_vocab();
            self.inner
                .overlaps_corpus(&vocab, text, order, overlap_ratio, overlap_cap)
        })
    }

    /// Successor counts of a context of casefolded words, or None.
    fn successors(&self, context: Vec<String>) -> Option<Vec<(String, u32)>> {
        self.inner.successors_of(&context)
    }

    #[pyo3(signature = (n, include_token=None, stopwords=None))]
    fn top_ngram_frequency(
        &self,
        py: Python<'_>,
        n: usize,
        include_token: Option<&str>,
        stopwords: Option<FxHashSet<String>>,
    ) -> Vec<(String, u32)> {
        let stopwords = stopwords.unwrap_or_default();
        py.detach(|| self.inner.top_ngrams(n, include_token, &stopwords))
    }
}

impl PyChain {
    fn inner_vocab(&self) -> std::sync::RwLockReadGuard<'_, vocab::Vocab> {
        self.inner.vocab_handle().read().unwrap()
    }
}

#[pyfunction]
fn normalize(text: &str) -> String {
    text::normalize(text)
}

#[pyfunction]
fn usable(content: &str) -> Option<String> {
    text::usable(content)
}

#[pyfunction]
fn casefold(text: &str) -> String {
    text::casefold(text)
}

#[pymodule]
fn _native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyCorpus>()?;
    m.add_class::<PyChain>()?;
    m.add_function(wrap_pyfunction!(normalize, m)?)?;
    m.add_function(wrap_pyfunction!(usable, m)?)?;
    m.add_function(wrap_pyfunction!(casefold, m)?)?;
    m.add("UNICODE_VERSION", unicode_tables::UNICODE_VERSION)?;
    m.add("MAX_ORDER_LIMIT", chain::MAX_ORDER_LIMIT)?;
    Ok(())
}
