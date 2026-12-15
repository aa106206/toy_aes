"""Features fit exclusively on training text; no score or ID enters features."""
import re
import unicodedata
from collections import Counter
import numpy as np
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import StandardScaler, normalize
from baseline import surface_features


class TopicBreadth:
    """Unsupervised response vocabulary associated with the given prompt text."""
    pair = re.compile(r'(?=([가-힣]{2}))')
    sentence_break = re.compile(r'[.!?\n]+')

    def fit(self, prompts, texts):
        self.sizes = Counter()
        self.total_df = Counter()
        self.prompt_df = {}
        for prompt, text in zip(prompts, texts, strict=True):
            pairs = set(self.pair.findall(text))
            self.sizes[prompt] += 1
            self.total_df.update(pairs)
            self.prompt_df.setdefault(prompt, Counter()).update(pairs)
        return self

    def values(self, prompt, text, *, leave_out=False):
        copied = set(self.pair.findall(prompt))
        sentences = [set(self.pair.findall(s)) - copied
                     for s in self.sentence_break.split(text)]
        pairs = set().union(*sentences)
        local = self.prompt_df[prompt]
        inside_n = self.sizes[prompt] - int(leave_out)
        outside_n = self.sizes.total() - self.sizes[prompt]
        topic = set()
        for pair in pairs:
            # Each pair contributes once per essay. Removing this document
            # affects the local rate but cancels out of the outside rate.
            inside = local[pair] - int(leave_out)
            outside = self.total_df[pair] - local[pair]
            if outside_n and inside >= 5 and inside * outside_n >= 5 * outside * inside_n:
                topic.add(pair)
        linked = set()
        for sentence in sentences:
            if not topic.isdisjoint(sentence):
                linked.update(sentence)
        scale = np.sqrt(max(1, len(pairs)))
        return len(topic) / scale, len(pairs - linked) / scale


class JamoAlternatives:
    """Local spelling contrasts learned from training text, pooled over prompts."""
    runs = re.compile(r'[가-힣]+')

    @classmethod
    def grams(cls, text):
        for run in cls.runs.findall(text):
            padded = '^' + run + '$'
            for i in range(len(run)):
                yield padded[i:i+3]

    @staticmethod
    def keys(gram):
        # Precomposed Hangul has 21 vowels and 28 final slots (including none).
        initial_vowel, final = divmod(ord(gram[1]) - ord('가'), 28)
        initial, vowel = divmod(initial_vowel, 21)
        left, right = gram[0], gram[2]
        return ((left, right, None, vowel, final),
                (left, right, initial, None, final),
                (left, right, initial, vowel, None))

    def fit(self, texts):
        self.counts = Counter(g for text in texts for g in self.grams(text))
        self.candidates = {}
        for gram, count in self.counts.items():
            if count >= 12:
                for key in self.keys(gram):
                    self.candidates.setdefault(key, []).append(gram)
        return self

    def rate(self, text, *, leave_out=False):
        positions = Counter(self.grams(text))
        own = positions if leave_out else Counter()
        flagged = 0
        for gram, frequency in positions.items():
            observed = self.counts[gram] - own[gram]
            if observed > 2:
                continue
            threshold = max(12, 20 * observed)
            if any(self.counts[alt] - own[alt] >= threshold
                   for key in self.keys(gram)
                   for alt in self.candidates.get(key, ()) if alt != gram):
                flagged += frequency
        return flagged / max(1, positions.total())


class SpacingFrequency:
    """Train-only rates of uncommon joins and spaces, pooled over prompts."""
    # Look ahead so the right syllable can also start the next boundary.
    boundary = re.compile(r'([가-힣])(\s*)(?=([가-힣]))')

    @classmethod
    def counts(cls, text):
        return Counter((left + right, bool(gap))
                       for left, gap, right in cls.boundary.findall(text))

    def fit(self, texts):
        self.totals = Counter()
        for text in texts:
            self.totals.update(self.counts(text))
        return self

    def rates(self, text, *, leave_out=False, directional=False, distinct=False):
        """Optionally count flagged types once, still normalizing by all boundaries."""
        own = self.counts(text)
        unusual = [0, 0]
        for (pair, spaced), occurrences in own.items():
            same = self.totals[pair, spaced]
            opposite = self.totals[pair, not spaced]
            if leave_out:
                same -= occurrences
                opposite -= own[pair, not spaced]
            support = same + opposite
            if support >= 12 and (opposite + .5) / (support + 1) > .95:
                # Deduplicate only after removing the entire document's counts.
                unusual[int(spaced)] += 1 if distinct else occurrences
        total = max(1, own.total())
        if directional:
            return unusual[0] / total, unusual[1] / total
        return (sum(unusual) / total,)

    def rate(self, text, *, leave_out=False):
        return self.rates(text, leave_out=leave_out)[0]


def jamo(text):
    return unicodedata.normalize("NFD", text)


def compact_text(text):
    """Keep the default lowercase conversion when overriding TF-IDF preprocessing."""
    return ''.join(text.lower().split())


def shared_numbers(text, prompt):
    """Count distinct matching digit runs before whitespace removal."""
    return len(set(re.findall(r'\d+', text)) & set(re.findall(r'\d+', prompt)))


def prompt_relation_features(row):
    """Lexical coverage and length-normalized novelty, without IDs or targets."""
    text = row['text']
    words = text.split()
    n = max(1, len(words))
    unique = set(words)
    prompt_words = set(row['prompt'].split())
    kws = [k.strip() for v in row['keywords'] for k in re.split(r'[(),]', v) if k.strip()]
    novel = len(unique - prompt_words)
    return [
        sum(k in text for k in kws) / max(1, len(kws)),
        len(unique & prompt_words) / max(1, len(prompt_words)),
        novel / n,
        novel / np.sqrt(n),
    ]


def hand_features(row, relations=False):
    text = row['text']
    words = text.split()
    n = max(1, len(words))
    base = surface_features(text)
    if not relations:
        return base
    sents = [s.strip() for s in re.split(r'[.!?\n]+', text) if s.strip()]
    bigrams = list(zip(words, words[1:]))
    unique = set(words)
    # Length-normalized novelty and prompt-copy proxies; not semantic truth claims.
    return base + [
        len(unique) / np.sqrt(n),
        len(set(bigrams)) / max(1, len(bigrams)),
        sum(len(set(s.split())) for s in sents) / n,
        np.mean([len(w) for w in words]) if words else 0,
        np.std([len(w) for w in words]) if words else 0,
        sum(len(w) >= 12 for w in words) / n,
        len(re.findall(r'\s{2,}', text)) / n,
        len(re.findall(r'[!?.,]', text)) / n,
        len(re.findall(r'예를|예컨대|때문|따라서|왜냐|그러므로', text)) / n,
        len(re.findall(r'\d+(?:\.\d+)?\s*(?:%|도|cm|km|kg|명|개|년|배)', text)) / n,
    ] + prompt_relation_features(row)


class Features:
    def __init__(self, cfg):
        self.cfg = cfg
        preprocess = jamo if cfg.get('jamo') else None
        if cfg.get('compact_text'):
            preprocess = compact_text
        self.vec = TfidfVectorizer(
            analyzer=cfg['analyzer'], ngram_range=(cfg['ngram_min'], cfg['ngram_max']),
            min_df=cfg['min_df'], max_features=cfg['max_features'], sublinear_tf=True,
            dtype=np.float32, preprocessor=preprocess)
        self.svd = TruncatedSVD(n_components=cfg['svd'], n_iter=5, random_state=42) if cfg['svd'] else None
        self.scaler = StandardScaler()

    @property
    def spacing_width(self):
        """Number of private expression columns, including spelling contrasts."""
        width = int(self.cfg.get('jamo_alternatives', False))
        if self.cfg.get('unusual_spacing'):
            width += 2 if self.cfg.get('directional_spacing') else 1
        return width

    def dense(self, frame, X, fit=False):
        parts = []
        if self.svd:
            parts.append(self.svd.fit_transform(X) if fit else self.svd.transform(X))
        if self.cfg['surface']:
            parts.append(np.asarray([hand_features(r, self.cfg['relations']) for r in frame.to_dict('records')]))
        if self.cfg.get('prompt_relations') and not (self.cfg['surface'] and self.cfg['relations']):
            parts.append(np.asarray([prompt_relation_features(r) for r in frame.to_dict('records')]))
        if not parts:
            parts = [np.zeros((len(frame), 1))]
        if self.cfg.get('unusual_spacing'):
            if fit:
                self.spacing = SpacingFrequency().fit(frame.text)
            rates = [self.spacing.rates(text, leave_out=fit,
                                        directional=self.cfg.get('directional_spacing'),
                                        distinct=self.cfg.get('distinct_spacing', False))
                     for text in frame.text]
            parts.append(np.asarray(rates))
        if self.cfg.get('jamo_alternatives'):
            if fit:
                self.spelling = JamoAlternatives().fit(frame.text)
            parts.append(np.asarray([[self.spelling.rate(t, leave_out=fit)] for t in frame.text]))
        if self.cfg.get('prompt_numbers'):
            # Keep the two reference-dependent columns last. This direct
            # comparison also works for prompts absent from the training set.
            parts.append(np.asarray([[shared_numbers(t, p)]
                                     for t, p in zip(frame.text, frame.prompt, strict=True)]))
        if self.cfg.get('topic_breadth'):
            if fit:
                self.topics = TopicBreadth().fit(frame.prompt, frame.text)
            parts.append(np.asarray([
                self.topics.values(p, t, leave_out=fit) if p in self.topics.sizes
                else (0., 0.) for p, t in zip(frame.prompt, frame.text)
            ]))
        Z = np.concatenate(parts, axis=1).astype(np.float32)
        Z = self.scaler.fit_transform(Z) if fit else self.scaler.transform(Z)
        if self.cfg.get('topic_breadth') and not fit:
            # A new prompt has no reference essays. Neutralize both weights.
            Z[~frame.prompt.isin(self.topics.sizes).to_numpy(), -2:] = 0
        return np.clip(Z, -10, 10).astype(np.float32)

    def _represent(self, frame, X, *, fit):
        """SVD uses frequency weights even when the skip uses only presence."""
        masked = self._mask_prompt(frame, X)
        Z = self.dense(frame, masked if self.cfg.get('mask_prompt_svd') else X, fit=fit)
        X = masked
        if self.cfg.get('presence_skip'):
            # Keep the loss of magnitude from prompt masking. Only the direction
            # now depends on term presence and training IDF instead of repetition.
            norms = np.sqrt(X.multiply(X).sum(axis=1).A1)
            X = X.copy()
            X.data = self.vec.idf_[X.indices]
            X = normalize(X, copy=False)
            X.data *= np.repeat(norms, np.diff(X.indptr))
        if self.cfg.get('cross_word_offsets'):
            X = self._append_cross_word(frame.text, X)
        return X, Z

    def _append_cross_word(self, texts, X):
        """Add skip offsets for compact phrases found only across whitespace."""
        if not self.cfg.get('compact_text') or self.cfg['analyzer'] != 'char':
            raise ValueError('Cross-word offsets require compact character features')
        terms = self.vec.get_feature_names_out()
        cross = X.copy()
        for i, text in enumerate(texts):
            original = text.lower()
            start, end = X.indptr[i:i+2]
            # Each active term already occurs after whitespace removal. Any
            # contiguous occurrence excludes it, even if it also spans words.
            keep = np.fromiter((len(term) in (2, 3) and term not in original
                                for term in terms[X.indices[start:end]]),
                               dtype=bool, count=end - start)
            cross.data[start:end] *= keep
        cross.eliminate_zeros()
        return hstack((X, cross), format='csr')

    def _mask_prompt(self, frame, X):
        """Remove shared phrases without renormalizing the surviving terms."""
        if not self.cfg.get('mask_prompt_phrases'):
            return X
        prompt = self.vec.transform(frame.prompt)
        phrases = np.fromiter((len(term) in (2, 3) for term in self.vec.get_feature_names_out()),
                              dtype=bool)
        # Replace prompt weights by a binary mask. Shared unigrams stay visible.
        prompt.data[:] = phrases[prompt.indices]
        prompt.eliminate_zeros()
        return (X - X.multiply(prompt)).tocsr()

    def fit_transform(self, frame):
        X = self.vec.fit_transform(frame.text)
        return self._represent(frame, X, fit=True)

    def transform(self, frame):
        X = self.vec.transform(frame.text)
        return self._represent(frame, X, fit=False)
