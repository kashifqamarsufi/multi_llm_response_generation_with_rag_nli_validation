"""
Computes semantic similarity between responses using
Sentence Transformers.

This module contains NO plotting logic and NO response
selection logic.
"""

import os
import re
import numpy as np

try:
    from sentence_transformers import SentenceTransformer
    ST_AVAILABLE = True
except ImportError:  # pragma: no cover - optional dependency fallback
    SentenceTransformer = None
    ST_AVAILABLE = False


# --------------------------------------------------------
# Load embedding model only when explicitly requested
# --------------------------------------------------------

_embedding_model = None


def _maybe_load_embedding_model():
    global _embedding_model

    if _embedding_model is not None:
        return _embedding_model

    if not ST_AVAILABLE:
        return None

    use_embeddings = os.environ.get("USE_SENTENCE_EMBEDDINGS", "").strip().lower()
    if use_embeddings not in {"1", "true", "yes", "on"}:
        return None

    try:
        _embedding_model = SentenceTransformer(
            "sentence-transformers/all-MiniLM-L6-v2",
            device="cpu",
        )
    except Exception:
        _embedding_model = None

    return _embedding_model


def _text_to_vector(text, vocab):
    tokens = re.findall(r"\w+", text.lower())
    vector = np.zeros(len(vocab), dtype=float)
    for token in tokens:
        if token in vocab:
            vector[vocab.index(token)] += 1
    return vector


def _cosine_similarity_matrix(embeddings: np.ndarray) -> np.ndarray:
    if embeddings.size == 0:
        return np.zeros((len(embeddings), len(embeddings)))

    norm = np.linalg.norm(embeddings, axis=1, keepdims=True)
    norm[norm == 0] = 1.0
    normalized = embeddings / norm
    return normalized.dot(normalized.T)


# --------------------------------------------------------
# Embeddings
# --------------------------------------------------------

def get_embeddings(texts: list[str]) -> np.ndarray:
    """
    Convert list of texts into sentence embeddings.

    Parameters
    ----------
    texts : list[str]

    Returns
    -------
    np.ndarray
    """
    embedding_model = _maybe_load_embedding_model()
    if embedding_model is not None:
        return embedding_model.encode(
            texts,
            convert_to_numpy=True,
            normalize_embeddings=True
        )

    tokens = [re.findall(r"\w+", text.lower()) for text in texts]
    vocab = sorted({token for tokens_list in tokens for token in tokens_list})

    if not vocab:
        return np.zeros((len(texts), 1), dtype=float)

    vectors = [
        _text_to_vector(text, vocab)
        for text in texts
    ]
    return np.vstack(vectors)


# --------------------------------------------------------
# Similarity Matrix
# --------------------------------------------------------

def similarity_matrix(texts: list[str]) -> np.ndarray:
    """
    Computes cosine similarity matrix.

    Example

            R1 R2 R3 R4

    R1

    R2

    R3

    R4
    """

    embeddings = get_embeddings(texts)

    return _cosine_similarity_matrix(embeddings)


# --------------------------------------------------------
# Pairwise Similarities
# --------------------------------------------------------

def pairwise_scores(texts: list[str]) -> dict:
    """
    Returns pairwise similarities.

    Example

    R1-R2 : 0.91
    R1-R3 : 0.82
    """

    sim = similarity_matrix(texts)

    scores = {}

    n = len(texts)

    for i in range(n):

        for j in range(i + 1, n):

            scores[f"R{i+1}-R{j+1}"] = float(sim[i][j])

    return scores


# --------------------------------------------------------
# Average Similarity
# --------------------------------------------------------

def average_similarity(texts: list[str]) -> list[float]:
    """
    Average similarity of every response
    with every other response.

    Returns

    [
        R1 score,
        R2 score,
        ...
    ]
    """

    sim = similarity_matrix(texts)

    averages = []

    for i in range(len(sim)):

        row = np.delete(sim[i], i)

        averages.append(float(np.mean(row)))

    return averages


# --------------------------------------------------------
# Overall Similarity
# --------------------------------------------------------

def overall_similarity(texts: list[str]) -> float:
    """
    Average similarity of entire response set.

    Used as

    - intra similarity
    - inter similarity
    """

    sim = similarity_matrix(texts)

    upper = []

    n = len(sim)

    for i in range(n):

        for j in range(i + 1, n):

            upper.append(sim[i][j])

    return float(np.mean(upper))


# --------------------------------------------------------
# Similarity Statistics
# --------------------------------------------------------

def similarity_statistics(texts: list[str]) -> dict:
    """
    Returns statistics of similarity matrix.
    """

    sim = similarity_matrix(texts)

    upper = []

    n = len(sim)

    for i in range(n):

        for j in range(i + 1, n):

            upper.append(sim[i][j])

    upper = np.array(upper)

    return {

        "mean": float(np.mean(upper)),

        "max": float(np.max(upper)),

        "min": float(np.min(upper)),

        "std": float(np.std(upper))

    }


# --------------------------------------------------------
# Analyze Responses
# --------------------------------------------------------

def analyze(texts: list[str]) -> dict:
    """
    Complete similarity analysis.

    Returns everything required by
    later modules.
    """

    return {

        "similarity_matrix":

            similarity_matrix(texts),

        "pairwise_scores":

            pairwise_scores(texts),

        "average_scores":

            average_similarity(texts),

        "overall_similarity":

            overall_similarity(texts),

        "statistics":

            similarity_statistics(texts)

    }