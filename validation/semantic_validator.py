"""
Semantic Validator

Computes semantic similarity between the
generated response and retrieved context.
"""

try:
    import torch
    from sentence_transformers import SentenceTransformer
    SEMANTIC_AVAILABLE = True
except ImportError:  # pragma: no cover - optional dependency fallback
    torch = None
    SentenceTransformer = None
    SEMANTIC_AVAILABLE = False


class SemanticValidator:

    def __init__(self):
        if SEMANTIC_AVAILABLE:
            try:
                self.model = SentenceTransformer("all-MiniLM-L6-v2")
            except Exception:
                self.model = None
        else:
            self.model = None

    # --------------------------------------------------

    def compare(

        self,

        response,

        context

    ):
        if self.model is None or torch is None:
            return {"semantic_similarity": 0.0}

        embeddings = self.model.encode(

            [response, context],

            convert_to_tensor=True,

            normalize_embeddings=True

        )

        similarity = torch.nn.functional.cosine_similarity(

            embeddings[0].unsqueeze(0),

            embeddings[1].unsqueeze(0)

        ).item()

        return {

            "semantic_similarity": float(similarity)

        }