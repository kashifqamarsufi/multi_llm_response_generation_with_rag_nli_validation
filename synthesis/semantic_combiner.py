"""
Semantic Combiner

Combines the best response from each LLM into one
semantic response by removing duplicate information.

"""

import re
import numpy as np

try:
    from sentence_transformers import SentenceTransformer
    ST_AVAILABLE = True
except ImportError:  # pragma: no cover - optional dependency fallback
    SentenceTransformer = None
    ST_AVAILABLE = False


class SemanticCombiner:

    def __init__(self):
        if ST_AVAILABLE:
            try:
                self.model = SentenceTransformer(
                    "all-MiniLM-L6-v2"
                )
            except Exception:
                self.model = None
        else:
            self.model = None


    def _cosine_similarity_matrix(self, embeddings: np.ndarray) -> np.ndarray:
        if embeddings.size == 0:
            return np.zeros((len(embeddings), len(embeddings)))

        norm = np.linalg.norm(embeddings, axis=1, keepdims=True)
        norm[norm == 0] = 1.0
        normalized = embeddings / norm
        return normalized.dot(normalized.T)

    # -----------------------------------------------------

    def split_sentences(self, text):

        sentences = re.split(

            r'(?<=[.!?])\s+',

            text.strip()

        )

        sentences = [

            s.strip()

            for s in sentences

            if s.strip()

        ]

        return sentences

    # -----------------------------------------------------

    def encode(self, sentences):
        if self.model is not None:
            return self.model.encode(
                sentences,
                convert_to_numpy=True,
                normalize_embeddings=True
            )

        vocab = sorted({
            token
            for sentence in sentences
            for token in re.findall(r"\w+", sentence.lower())
        })
        if not vocab:
            return np.zeros((len(sentences), 1), dtype=float)

        indices = {word: i for i, word in enumerate(vocab)}
        embeddings = []
        for sentence in sentences:
            vector = np.zeros(len(vocab), dtype=float)
            for token in re.findall(r"\w+", sentence.lower()):
                vector[indices[token]] += 1
            embeddings.append(vector)
        return np.vstack(embeddings)

    # -----------------------------------------------------

    def remove_duplicates(

        self,

        sentences,

        threshold=0.80

    ):

        if len(sentences) <= 1:

            return {

                "sentences": sentences,

                "selected_indices": list(range(len(sentences))),
                "matrix": [[1.0]] if sentences else []

            }

        embeddings = self.encode(

            sentences

        )

        sim = self._cosine_similarity_matrix(

            embeddings

        )

        selected = []

        selected_ids = []

        for i in range(len(sentences)):

            keep = True

            for j in selected_ids:

                if sim[i][j] >= threshold:

                    keep = False

                    break

            if keep:

                selected.append(

                    sentences[i]

                )

                selected_ids.append(i)

        return {

            "sentences": selected,
            "selected_indices": selected_ids,

            "matrix": sim

        }

    # -----------------------------------------------------

    def combine(

        self,

        responses

    ):

        """
        Input

        {
            "tinyllama": "...",
            "mistral": "...",
            "phi3": "..."
        }

        """

        all_sentences = []

        source = []

        for model, response in responses.items():

            sentences = self.split_sentences(

                response

            )

            for s in sentences:

                all_sentences.append(s)

                source.append(model)

        result = self.remove_duplicates(

            all_sentences

        )

        combined = " ".join(

            result["sentences"]

        )

        return {

            "combined_response": combined,

            "selected_sentences": result["sentences"],

            "sentence_sources": [source[i] for i in result["selected_indices"]],
            "all_sentence_sources": source,

            "sentence_similarity": result["matrix"]

        }