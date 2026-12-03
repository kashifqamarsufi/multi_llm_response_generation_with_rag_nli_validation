"""
NLI Validator

Validates whether the synthesized response
is supported by the retrieved RAG context.

Returns:
- Prediction
- Confidence
- Entailment Score
- Neutral Score
- Contradiction Score
- Validation Score
- Supported Flag
- Risk Level
"""

import os

try:
    import torch
    from transformers import (
        AutoTokenizer,
        AutoModelForSequenceClassification
    )
    TORCH_AVAILABLE = True
except ImportError:  # pragma: no cover - optional dependency fallback
    torch = None
    AutoTokenizer = None
    AutoModelForSequenceClassification = None
    TORCH_AVAILABLE = False


class NLIValidator:

    def __init__(self):
        self.model_name = os.environ.get("RAG_NLI_CHECKPOINT") or (
            "MoritzLaurer/"
            "DeBERTa-v3-base-mnli-fever-anli"
        )

        self.available = TORCH_AVAILABLE and AutoTokenizer is not None and AutoModelForSequenceClassification is not None

        if not self.available:
            self.device = "cpu"
            self.id2label = {
                0: "entailment",
                1: "neutral",
                2: "contradiction",
            }
            return

        self.device = "cpu"
        if os.environ.get("RAG_NLI_DEVICE") != "cpu" and torch.cuda.is_available():
            try:
                torch.cuda.empty_cache()
                self.device = "cuda"
            except Exception:
                self.device = "cpu"

        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_name
        )

        self.model = AutoModelForSequenceClassification.from_pretrained(
            self.model_name
        )

        try:
            self.model.to(self.device)
            self.model.eval()
        except RuntimeError:
            self.device = "cpu"
            self.model.to(self.device)
            self.model.eval()

        self.id2label = {
            int(idx): label.lower()
            for idx, label in self.model.config.id2label.items()
        }
        if set(self.id2label.values()) != {"entailment", "neutral", "contradiction"}:
            raise ValueError(f"Unsupported NLI label map: {self.id2label}")

    # --------------------------------------------------

    def validate(
        self,
        claim,
        evidence
    ):
        if not self.available:
            return {
                "prediction": "Neutral",
                "confidence": 0.0,
                "entailment": 0.0,
                "neutral": 1.0,
                "contradiction": 0.0,
                "validation_score": 0.5,
                "supported": False,
                "risk_level": "Low",
            }

        inputs = self.tokenizer(
            evidence,
            claim,
            truncation=True,
            padding=True,
            max_length=512,
            return_tensors="pt"
        )

        inputs = {
            key: value.to(self.device)
            for key, value in inputs.items()
        }

        with torch.no_grad():
            outputs = self.model(**inputs)

        probabilities = torch.softmax(
            outputs.logits,
            dim=1
        )[0]

        scores = {
            "entailment": 0.0,
            "neutral": 0.0,
            "contradiction": 0.0
        }

        for index, probability in enumerate(probabilities):

            label = self.id2label[index]

            if "entail" in label:
                scores["entailment"] = float(probability)

            elif "neutral" in label:
                scores["neutral"] = float(probability)

            elif "contra" in label:
                scores["contradiction"] = float(probability)

        prediction = self.id2label[
            int(torch.argmax(probabilities))
        ].capitalize()

        confidence = float(
            torch.max(probabilities)
        )

        validation_score = max(
            0.0,
            min(
                1.0,
                scores["entailment"]
                - scores["contradiction"]
                + 0.5
            )
        )

        supported = (
            prediction == "Entailment"
            and confidence >= 0.80
        )

        if scores["contradiction"] >= 0.60:
            risk = "High"

        elif scores["neutral"] >= 0.50:
            risk = "Medium"

        else:
            risk = "Low"

        return {

            "prediction": prediction,

            "confidence": confidence,

            "entailment": scores["entailment"],

            "neutral": scores["neutral"],

            "contradiction": scores["contradiction"],

            "validation_score": validation_score,

            "supported": supported,

            "risk_level": risk

        }

    # --------------------------------------------------

    def verify(
        self,
        response,
        rag_context
    ):

        return self.validate(
            claim=response,
            evidence=rag_context
        )