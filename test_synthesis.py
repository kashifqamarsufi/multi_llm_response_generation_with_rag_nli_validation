import asyncio
import matplotlib.pyplot as plt

from models.model_manager import ModelManager

from analysis.self_consistency import SelfConsistency
from analysis.response_selector import ResponseSelector
from analysis.visualization import Visualizer

from synthesis.synthesizer import Synthesizer


async def main():

    query = input("Enter Query : ")

    manager = ModelManager()

    self_consistency = SelfConsistency()

    selector = ResponseSelector()

    synthesizer = Synthesizer()

    visualizer = Visualizer()

    print("\nGenerating Responses...\n")

    # ==================================================
    # Generate 4 responses from each model
    # ==================================================

    all_responses = {}

    for model in manager.get_models():

        responses = await manager.generate_one_model(

            model=model,

            prompt=query,

            num_responses=4

        )

        all_responses[model] = responses

    # ==================================================
    # Self Consistency
    # ==================================================

    self_results = {}

    print("\n")
    print("=" * 100)
    print("SELF CONSISTENCY")
    print("=" * 100)

    for model, responses in all_responses.items():

        result = self_consistency.evaluate(

            responses

        )

        self_results[model] = result

        print(f"\n{model.upper()}")

        print("-" * 70)

        for i, response in enumerate(responses):

            print(f"\nResponse {i+1}")

            print(response)

        print()

        print(

            "Self Consistency :",

            round(result["self_consistency"], 4)

        )

        print(

            "Selected Response :",

            f"R{result['best_index']+1}"

        )

    # ==================================================
    # Select Best Responses
    # ==================================================

    selected = selector.select(

        all_responses

    )

    print("\n")
    print("=" * 100)
    print("SELECTED RESPONSES")
    print("=" * 100)

    for model, response in selected["selected_responses"].items():

        print()

        print(model.upper())

        print("-" * 70)

        print(response)

    # ==================================================
    # Semantic Synthesis
    # ==================================================

    synthesis = synthesizer.synthesize(

        selected["selected_responses"]

    )

    print("\n")
    print("=" * 100)
    print("COMBINED RESPONSE")
    print("=" * 100)

    print()

    print(

        synthesis["combined_response"]

    )

    # ==================================================
    # Consensus
    # ==================================================

    print("\n")
    print("=" * 100)
    print("CONSENSUS")
    print("=" * 100)

    print()

    print(

        "Consensus Score :",

        round(

            synthesis["consensus_score"],

            4

        )

    )

    print()

    print("Pairwise Similarity")

    print("-" * 70)

    for pair, score in synthesis["pairwise_scores"].items():

        print(

            f"{pair:<25} {score:.4f}"

        )

    print()

    print("Average Similarity")

    print("-" * 70)

    for model, score in synthesis["average_scores"].items():

        print(

            f"{model:<15} {score:.4f}"

        )

    # ==================================================
    # Visualizations
    # ==================================================

    heatmap = visualizer.similarity_heatmap(

        synthesis["similarity_matrix"],

        labels=list(

            selected["selected_responses"].keys()

        ),

        title="Inter-Model Consensus"

    )

    network = visualizer.similarity_network(

        synthesis["similarity_matrix"],

        labels=list(

            selected["selected_responses"].keys()

        )

    )

    radar = visualizer.radar_chart(

        list(

            synthesis["average_scores"].values()

        ),

        labels=list(

            synthesis["average_scores"].keys()

        ),

        title="Consensus Radar"

    )

    plt.show()

    print("\n")
    print("=" * 100)
    print("SYNTHESIS TEST PASSED")
    print("=" * 100)


if __name__ == "__main__":

    asyncio.run(main())