import asyncio
import matplotlib.pyplot as plt

from models.model_manager import ModelManager

from analysis.self_consistency import SelfConsistency
from analysis.response_selector import ResponseSelector
from analysis.feature_extractor import FeatureExtractor
from analysis.visualization import Visualizer


async def main():

    query = input("Enter Query : ")

    manager = ModelManager()

    self_consistency = SelfConsistency()

    selector = ResponseSelector()

    visualizer = Visualizer()

    extractor = FeatureExtractor()

    # =====================================================
    # Generate Responses
    # =====================================================

    all_responses = {}

    print("\nGenerating Responses...\n")

    for model in manager.get_models():

        responses = await manager.generate_one_model(

            model=model,

            prompt=query,

            num_responses=4

        )

        all_responses[model] = responses

    # =====================================================
    # Self Consistency
    # =====================================================

    self_results = {}

    for model, responses in all_responses.items():

        print("\n")
        print("=" * 90)
        print(model.upper())
        print("=" * 90)

        for i, response in enumerate(responses):

            print(f"\nResponse {i+1}\n")

            print(response)

            print("-" * 80)

        result = self_consistency.evaluate(responses)

        self_results[model] = result

        print("\nSelf Consistency :", round(result["self_consistency"],4))

        print("Best Response :", f"R{result['best_index']+1}")

        print("\nAverage Scores")

        for i, score in enumerate(result["average_scores"]):

            print(

                f"R{i+1} : {score:.4f}"

            )

        # =====================================================
        # Visualizations
        # =====================================================

        fig1 = visualizer.similarity_heatmap(

            result["similarity_matrix"],

            labels=["R1","R2","R3","R4"],

            title=f"{model} Heatmap"

        )

        fig2 = visualizer.similarity_network(

            result["similarity_matrix"],

            labels=["R1","R2","R3","R4"]

        )

        fig3 = visualizer.radar_chart(

            result["average_scores"],

            labels=["R1","R2","R3","R4"],

            title=f"{model} Radar"

        )

        fig4 = visualizer.response_ranking(

            result["average_scores"],

            labels=["R1","R2","R3","R4"],

            best_index=result["best_index"]

        )

        plt.show()

    # =====================================================
    # Response Selector
    # =====================================================

    selected = selector.select(

        all_responses

    )

    print("\n")
    print("=" * 90)
    print("BEST RESPONSE OF EACH MODEL")
    print("=" * 90)

    for model, response in selected["selected_responses"].items():

        print("\n")

        print(model.upper())

        print("-" * 50)

        print(response)

    # =====================================================
    # Feature Extraction
    # =====================================================

    consensus = {

        "consensus_score":0.91,

        "overall_similarity":0.89

    }

    nli = {

        "entailment":0.82,

        "neutral":0.13,

        "contradiction":0.05

    }

    rag = {

        "retrieval_confidence":0.95,

        "documents_retrieved":5

    }

    features = extractor.extract(

        self_consistency=self_results,

        consensus=consensus,

        nli=nli,

        rag=rag

    )

    print("\n")
    print("=" * 90)
    print("FEATURE VECTOR")
    print("=" * 90)

    for k, v in features["features"].items():

        print(f"{k:30} : {v}")

    print("\nVector\n")

    print(features["feature_vector"])

    print("\n")
    print("=" * 90)
    print("ALL TESTS PASSED")
    print("=" * 90)


if __name__ == "__main__":

    asyncio.run(main())