"""
Consensus Module

Computes semantic agreement between the
best responses selected from each LLM.

Input

{
    "tinyllama": "...",
    "mistral": "...",
    "phi3": "..."
}

Outputs

• Similarity Matrix
• Pairwise Similarity
• Average Similarity
• Consensus Score
"""

import re
import numpy as np

try:
    from sentence_transformers import SentenceTransformer
    ST_AVAILABLE = True
except ImportError:  # pragma: no cover - optional dependency fallback
    SentenceTransformer = None
    ST_AVAILABLE = False


class Consensus:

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

    def embeddings(self, responses):
        if self.model is not None:
            return self.model.encode(
                responses,
                convert_to_numpy=True,
                normalize_embeddings=True
            )

        vocab = sorted({
            token
            for text in responses
            for token in re.findall(r"\w+", text.lower())
        })
        if not vocab:
            return np.zeros((len(responses), 1), dtype=float)

        vectors = []
        for text in responses:
            vector = np.zeros(len(vocab), dtype=float)
            for token in re.findall(r"\w+", text.lower()):
                if token in vocab:
                    vector[vocab.index(token)] += 1
            vectors.append(vector)
        return np.vstack(vectors)

    # -----------------------------------------------------

    def similarity_matrix(self, responses):

        embeddings = self.embeddings(

            responses

        )

        return self._cosine_similarity_matrix(

            embeddings

        )

    # -----------------------------------------------------

    def pairwise_scores(

        self,

        matrix,

        labels

    ):

        scores = {}

        n = len(labels)

        for i in range(n):

            for j in range(i + 1, n):

                scores[
                    f"{labels[i]} ↔ {labels[j]}"
                ] = float(matrix[i][j])

        return scores

    # -----------------------------------------------------

    def average_scores(

        self,

        matrix

    ):

        scores = []

        for i in range(len(matrix)):

            row = np.delete(

                matrix[i],

                i

            )

            scores.append(

                float(np.mean(row)) if row.size else None

            )

        return scores

    # -----------------------------------------------------

    def overall_consensus(

        self,

        matrix

    ):

        values = []

        n = len(matrix)

        for i in range(n):

            for j in range(i + 1, n):

                values.append(

                    matrix[i][j]

                )

        return float(

            np.mean(values)

        ) if values else None

    # -----------------------------------------------------

    def evaluate(

        self,

        responses

    ):

        """
        responses

        {
            "tinyllama":"...",

            "mistral":"...",

            "phi3":"..."
        }
        """

        labels = list(

            responses.keys()

        )

        texts = list(

            responses.values()

        )

        matrix = self.similarity_matrix(

            texts

        )

        pairwise = self.pairwise_scores(

            matrix,

            labels

        )

        averages = self.average_scores(

            matrix

        )

        consensus = self.overall_consensus(

            matrix

        )

        return {

            "similarity_matrix": matrix,

            "pairwise_scores": pairwise,

            "average_scores": {

                label: score

                for label, score in zip(

                    labels,

                    averages

                )

            },

            "consensus_score": consensus

        }