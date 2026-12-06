"""

Manages all LLM communication.

Supports

1. Generate one response
2. Generate multiple responses from one model
3. Generate responses from all models in parallel
"""

import os
import asyncio
import time

from models.ollama_client import OllamaClient
from models.generation import NoEligibleSamples, candidate_issue


class ModelManager:

    def __init__(self):

        self.client = OllamaClient()

        self.models = [

            "tinyllama",

            "mistral",

            "phi3"

        ]

    # ---------------------------------------------------
    # Available Models
    # ---------------------------------------------------

    def get_models(self):

        return self.models

    # ---------------------------------------------------
    # Generate ONE response
    # ---------------------------------------------------

    async def generate(

        self,

        model,

        prompt,

        temperature=0.8

    ):

        return await self.client.generate(

            model=model,

            prompt=prompt,

            temperature=temperature

        )

    # ---------------------------------------------------
    # Generate MULTIPLE responses from ONE model
    # ---------------------------------------------------

    async def generate_one_model(

        self,

        model,

        prompt,

        num_responses=4,

        temperature=0.8

    ):

        tasks = [

            self.generate(

                model=model,

                prompt=prompt,

                temperature=temperature

            )

            for _ in range(num_responses)

        ]

        responses = await asyncio.gather(*tasks)

        return responses

    # ---------------------------------------------------
    # Generate responses from ALL models
    # ---------------------------------------------------

    async def generate_all(

        self,

        state,

        num_responses=4,

        temperature=0.8

    ):

        start = time.time()

        state.rejected_samples = {}

        async def generate_model(model):
            try:
                samples = await self.generate_one_model(
                    model=model, prompt=f"{state.query}\n{state.feedback}" if state.feedback else state.query,
                    num_responses=num_responses, temperature=temperature)
                usable, rejected = [], []
                for text in samples:
                    reason = candidate_issue(text, state.feedback or "")
                    if reason:
                        rejected.append({"reason": reason, "response": str(text)})
                    else:
                        usable.append(text)
                if rejected:
                    state.rejected_samples[model] = rejected
                    state.log(f"Excluded {len(rejected)} incomplete or echoed {model} samples.")
                    if len(usable) < 2:
                        state.log(f"Insufficient {model} samples for self-consistency.")
                        return []
                return usable
            except Exception as exc:
                state.log(f"Generator {model} failed: {type(exc).__name__}: {exc}")
                return []

        if os.environ.get("OLLAMA_MAX_LOADED_MODELS") == "1":
            results = [await generate_model(model) for model in self.models]
        else:
            results = await asyncio.gather(*(generate_model(model) for model in self.models))
        state.raw_responses = {m: rows for m, rows in zip(self.models, results) if rows}
        if not state.raw_responses and state.rejected_samples:
            raise NoEligibleSamples("No model returned enough eligible samples for self-consistency.")
        if not state.raw_responses:
            raise RuntimeError("All dashboard generators failed: " + " | ".join(state.logs[-len(self.models):]))

        state.generation_time = (

            time.time() - start

        )

        state.log(

            f"Collected {sum(map(len, state.raw_responses.values()))} responses from {len(state.raw_responses)} models."

        )

        return state