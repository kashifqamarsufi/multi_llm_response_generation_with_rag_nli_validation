"""
Test Validation Module

Tests the complete validation pipeline.

1. NLI Validation
2. Entity Validation
3. Number Validation
4. Semantic Validation
"""

from validation.fact_validator import FactValidator


def main():

    print("=" * 100)
    print("VALIDATION MODULE TEST")
    print("=" * 100)

    response = input("\nEnter LLM Response:\n\n")

    print()

    context = input("Enter Retrieved Context:\n\n")

    print("\nLoading validator...\n")

    validator = FactValidator()

    print("Running validation...\n")

    result = validator.validate(

        response=response,

        retrieved_context=context

    )

    # -------------------------------------------------
    # NLI
    # -------------------------------------------------

    print("=" * 100)
    print("NLI RESULT")
    print("=" * 100)

    print(f"Prediction        : {result['prediction']}")
    print(f"Confidence        : {result['confidence']:.3f}")

    print()

    print(f"Entailment        : {result['entailment']:.3f}")
    print(f"Neutral           : {result['neutral']:.3f}")
    print(f"Contradiction     : {result['contradiction']:.3f}")

    # -------------------------------------------------
    # Entity Validation
    # -------------------------------------------------

    print("\n")
    print("=" * 100)
    print("ENTITY VALIDATION")
    print("=" * 100)

    print(
        f"Entity Similarity : "
        f"{result['entity_similarity']:.3f}"
    )

    print("\nMatched Entities")

    if result["matched_entities"]:

        for entity in result["matched_entities"]:

            print(f"  {entity}")

    else:

        print("  None")

    print("\nMissing Entities")

    if result["missing_entities"]:

        for entity in result["missing_entities"]:

            print(f"  {entity}")

    else:

        print("  None")

    print("\nExtra Entities")

    if result["extra_entities"]:

        for entity in result["extra_entities"]:

            print(f"  {entity}")

    else:

        print("  None")

    # -------------------------------------------------
    # Number Validation
    # -------------------------------------------------

    print("\n")
    print("=" * 100)
    print("NUMBER VALIDATION")
    print("=" * 100)

    print(
        f"Number Similarity : "
        f"{result['number_similarity']:.3f}"
    )

    print("\nMatched Numbers")

    if result["matched_numbers"]:

        for number in result["matched_numbers"]:

            print(f"  {number}")

    else:

        print("  None")

    print("\nMissing Numbers")

    if result["missing_numbers"]:

        for number in result["missing_numbers"]:

            print(f"  {number}")

    else:

        print("  None")

    print("\nExtra Numbers")

    if result["extra_numbers"]:

        for number in result["extra_numbers"]:

            print(f"  {number}")

    else:

        print("  None")

    # -------------------------------------------------
    # Semantic Validation
    # -------------------------------------------------

    print("\n")
    print("=" * 100)
    print("SEMANTIC VALIDATION")
    print("=" * 100)

    print(
        f"Semantic Similarity : "
        f"{result['semantic_similarity']:.3f}"
    )

    # -------------------------------------------------

    print("\n")
    print("=" * 100)
    print("VALIDATION FEATURES")
    print("=" * 100)

    print(f"NLI Entailment      : {result['entailment']:.3f}")
    print(f"NLI Neutral         : {result['neutral']:.3f}")
    print(f"NLI Contradiction   : {result['contradiction']:.3f}")
    print(f"Entity Similarity   : {result['entity_similarity']:.3f}")
    print(f"Number Similarity   : {result['number_similarity']:.3f}")
    print(f"Semantic Similarity : {result['semantic_similarity']:.3f}")

    print("\n")
    print("=" * 100)
    print("VALIDATION MODULE COMPLETED")
    print("=" * 100)


if __name__ == "__main__":

    main()