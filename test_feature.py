"""
Test Feature Engineering

Tests the complete Feature Engineering module.

Pipeline

1. Validation
2. Feature Extraction
3. Feature Vector Creation
4. CSV Logging
"""

from validation.fact_validator import FactValidator

from feature_engineering.feature_extractor import FeatureExtractor
from feature_engineering.feature_vector import FeatureVector
from feature_engineering.dataset_builder import CSVLogger


def main():

    print("=" * 100)
    print("FEATURE ENGINEERING TEST")
    print("=" * 100)

    query = input("\nEnter Query:\n\n")

    model_name = input("\nEnter Model Name:\n\n")

    response = input("\nEnter LLM Response:\n\n")

    context = input("\nEnter Retrieved Context:\n\n")

    print("\nRunning Validation...\n")

    validator = FactValidator()

    validation_result = validator.validate(

        response=response,

        retrieved_context=context

    )

    # -------------------------------------------------------
    # Dummy Retrieval Features
    # (replace later using retrieval module)
    # -------------------------------------------------------

    retrieval_result = {

        "retrieval_score": 1.0,

        "documents_retrieved": 1,

        "context_length": len(context.split())

    }

    # -------------------------------------------------------
    # Dummy Generation Features
    # (replace later using generation module)
    # -------------------------------------------------------

    generation_result = {

        "self_consistency": 0.0,

        "consensus_score": 0.0,

        "semantic_combination": 0.0

    }

    # -------------------------------------------------------

    extractor = FeatureExtractor()

    feature_dictionary = extractor.extract(

        query=query,

        model_name=model_name,

        response=response,

        retrieved_context=context,

        retrieval_result=retrieval_result,

        validation_result=validation_result,

        generation_result=generation_result

    )

    print("=" * 100)
    print("FEATURE DICTIONARY")
    print("=" * 100)

    for key, value in feature_dictionary.items():

        print(f"{key:30}: {value}")

    # -------------------------------------------------------

    vectorizer = FeatureVector()

    feature_vector = vectorizer.transform(

        feature_dictionary

    )

    feature_names = vectorizer.feature_names()

    print("\n")

    print("=" * 100)
    print("FEATURE VECTOR")
    print("=" * 100)

    for name, value in zip(

        feature_names,

        feature_vector

    ):

        print(f"{name:30}: {value}")

    # -------------------------------------------------------

    logger = CSVLogger()

    logger.append(

        feature_dictionary=feature_dictionary,

        feature_vector=feature_vector,

        feature_names=feature_names,

        selected=0

    )

    print("\n")

    print("=" * 100)
    print("CSV LOGGER")
    print("=" * 100)

    print("Features successfully saved.")

    print("Dataset Location:")

    print(logger.get_dataset_path())

    print("\n")

    print("=" * 100)
    print("FEATURE ENGINEERING TEST COMPLETED")
    print("=" * 100)


if __name__ == "__main__":

    main()