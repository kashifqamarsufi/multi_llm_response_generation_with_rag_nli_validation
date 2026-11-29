"""
Test Master Pipeline

Runs the complete pipeline and prints every stage.

Flow

Query
 ↓
Generation
 ↓
Self Consistency
 ↓
Selection
 ↓
Semantic Fusion
 ↓
Retrieval
 ↓
Validation
 ↓
Feature Engineering
 ↓
Decision Engine
 ↓
Final Response
"""

from pipeline import Pipeline


def divider(title):

    print("\n")
    print("=" * 100)
    print(title)
    print("=" * 100)


def section(title):

    print("\n" + title)
    print("-" * len(title))


def main():

    divider("MASTER PIPELINE TEST")

    query = input("\nEnter Query:\n\n")

    print("\nRunning Pipeline...\n")

    ##########################################################
    # Disable Decision Engine until XGBoost is trained
    ##########################################################

    pipeline = Pipeline(

        use_decision_engine=True

    )

    result = pipeline.run(query)

    ##########################################################
    # Attempt History
    ##########################################################

    for stage in result["history"]:

        divider(

            f"ATTEMPT {stage['attempt']}"

        )

        ######################################################

        section("Raw Responses")

        for model, responses in stage["responses"].items():

            print(f"\n{model.upper()}")

            for i, response in enumerate(responses, start=1):

                print(f"\nResponse {i}")

                print(response)

        ######################################################

        section("Selected Responses")

        for model, response in stage["selected"].items():

            print(f"\n{model.upper()}")

            print(response)

        ######################################################

        section("Synthesized Response")

        print(stage["fusion"])

        ######################################################

        section("Retrieved Context")

        print(stage["retrieved_context"])

        ######################################################

        divider("VALIDATION")

        for key, value in stage["validation"].items():

            print(f"{key:<35}: {value}")

        ######################################################

        divider("FEATURES")

        for key, value in stage["features"].items():

            print(f"{key:<35}: {value}")

        ######################################################

        divider("DECISION")

        if stage["decision"] is None:

            print("Decision Engine Disabled")

        else:

            for key, value in stage["decision"].items():

                print(f"{key:<35}: {value}")

    ##########################################################
    # Final Output
    ##########################################################

    divider("FINAL RESULT")

    print(f"Status              : {result['status']}")

    print(f"Execution Time      : {result['execution_time']:.2f} sec")

    section("Final Response")

    print(result["response"])

    section("Retrieved Context")

    print(result["retrieved_context"])

    divider("PIPELINE TEST COMPLETED")


if __name__ == "__main__":

    main()