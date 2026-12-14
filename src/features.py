"""Features fit exclusively on training text; no score or ID enters features."""
import re
import unicodedata
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import StandardScaler
from baseline import surface_features


def jamo(text):
    return unicodedata.normalize("NFD", text)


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
        self.vec = TfidfVectorizer(
            analyzer=cfg['analyzer'], ngram_range=(cfg['ngram_min'], cfg['ngram_max']),
            min_df=cfg['min_df'], max_features=cfg['max_features'], sublinear_tf=True,
            dtype=np.float32, preprocessor=jamo if cfg.get('jamo') else None)
        self.svd = TruncatedSVD(n_components=cfg['svd'], n_iter=5, random_state=42) if cfg['svd'] else None
        self.scaler = StandardScaler()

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
        Z = np.concatenate(parts, axis=1).astype(np.float32)
        Z = self.scaler.fit_transform(Z) if fit else self.scaler.transform(Z)
        return np.clip(Z, -10, 10).astype(np.float32)

    def fit_transform(self, frame):
        X = self.vec.fit_transform(frame.text)
        return X, self.dense(frame, X, fit=True)

    def transform(self, frame):
        X = self.vec.transform(frame.text)
        return X, self.dense(frame, X)
