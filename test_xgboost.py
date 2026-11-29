"""
Test Decision Engine

Tests a trained XGBoost Decision Engine.
"""

from decision_engine.decision_engine import DecisionEngine


def main():

    print("=" * 100)
    print("DECISION ENGINE TEST")
    print("=" * 100)

    feature_vector = {

        "entailment":
            float(input("Entailment Score            : ")),

        "neutral":
            float(input("Neutral Score               : ")),

        "contradiction":
            float(input("Contradiction Score         : ")),

        "entity_similarity":
            float(input("Entity Similarity           : ")),

        "matched_entity_count":
            int(input("Matched Entity Count        : ")),

        "missing_entity_count":
            int(input("Missing Entity Count        : ")),

        "extra_entity_count":
            int(input("Extra Entity Count          : ")),

        "number_similarity":
            float(input("Number Similarity           : ")),

        "matched_number_count":
            int(input("Matched Number Count        : ")),

        "missing_number_count":
            int(input("Missing Number Count        : ")),

        "extra_number_count":
            int(input("Extra Number Count          : ")),

        "semantic_similarity":
            float(input("Semantic Similarity         : "))

    }

    attempt = int(input("\nCurrent Attempt : "))

    engine = DecisionEngine(max_attempts=3)

    result = engine.decide(

        feature_vector,

        attempt

    )

    print("\n")

    print("=" * 100)
    print("DECISION")
    print("=" * 100)

    print(f"Action              : {result['action']}")
    print(f"Prediction          : {result['prediction']}")
    print(f"Accept Probability  : {result['accept_probability']:.4f}")
    print(f"Reject Probability  : {result['reject_probability']:.4f}")

    print()

    if engine.should_accept(result):

        print("✓ ACCEPT")

    elif engine.should_continue(result):

        print("↻ REGENERATE")

    else:

        print("⚠ FLAG")

    print()

    print("=" * 100)


if __name__ == "__main__":

    main()