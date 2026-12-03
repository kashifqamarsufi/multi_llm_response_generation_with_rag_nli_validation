import asyncio

from state.pipeline_state import PipelineState

from models.model_manager import ModelManager


async def main():

    state = PipelineState()

    state.query = input("Enter Query : ")

    manager = ModelManager()

    state = await manager.generate_all(state)

    print("\n")

    print("="*80)

    print("RAW RESPONSES")

    print("="*80)

    for model in state.raw_responses:

        print(f"\n{model.upper()}")

        print("-"*60)

        for i, response in enumerate(

            state.raw_responses[model],

            start=1

        ):

            print(f"\nResponse {i}\n")

            print(response[:500])

    print("\n")

    print("="*80)

    print("Generation Time")

    print("="*80)

    print(state.generation_time)

    print("\n")

    print("="*80)

    print("Logs")

    print("="*80)

    for log in state.logs:

        print(log)


if __name__ == "__main__":
    asyncio.run(main())