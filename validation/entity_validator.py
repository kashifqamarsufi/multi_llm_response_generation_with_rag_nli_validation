"""
Entity Validator

Extracts named entities using spaCy and compares
them between the generated response and the
retrieved RAG context.
"""

try:
    import spacy
    SPACY_AVAILABLE = True
except ImportError:  # pragma: no cover - optional dependency fallback
    spacy = None
    SPACY_AVAILABLE = False


class EntityValidator:

    def __init__(self):
        if SPACY_AVAILABLE:
            try:
                self.nlp = spacy.load("en_core_web_sm")
            except Exception:
                self.nlp = None
        else:
            self.nlp = None

    # --------------------------------------------------

    def extract_entities(self, text):
        if self.nlp is None:
            return []

        doc = self.nlp(text)

        entities = []

        seen = set()

        for ent in doc.ents:

            value = ent.text.strip()

            label = ent.label_

            key = (label, value.lower())

            if key in seen:
                continue

            seen.add(key)

            entities.append({

                "text": value,

                "label": label

            })

        return entities

    # --------------------------------------------------

    def compare(self, response, context):

        response_entities = self.extract_entities(response)

        context_entities = self.extract_entities(context)

        response_set = {

            (e["label"], e["text"].lower())

            for e in response_entities

        }

        context_set = {

            (e["label"], e["text"].lower())

            for e in context_entities

        }

        matched = sorted(

            response_set & context_set

        )

        missing = sorted(

            response_set - context_set

        )

        extra = sorted(

            context_set - response_set

        )

        if len(response_set | context_set) == 0:

            similarity = 1.0

        else:

            similarity = (

                len(matched)

                /

                len(response_set | context_set)

            )

        return {

            "entity_similarity": similarity,

            "matched_entities": matched,

            "missing_entities": missing,

            "extra_entities": extra,

            "response_entities": response_entities,

            "context_entities": context_entities

        }