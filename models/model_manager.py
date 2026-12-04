"""

Manages all LLM communication.

Supports

1. Generate one response
2. Generate multiple responses from one model
3. Generate responses from all models in parallel
"""

import asyncio
import time

from models.ollama_client import OllamaClient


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

        tasks = [

            self.generate_one_model(

                model=model,

                prompt=f"{state.query}\n{state.feedback}" if state.feedback else state.query,

                num_responses=num_responses,

                temperature=temperature

            )

            for model in self.models

        ]

        results = await asyncio.gather(*tasks)

        state.raw_responses = {

            model: responses

            for model, responses in zip(

                self.models,

                results

            )

        }

        state.generation_time = (

            time.time() - start

        )

        state.log(

            f"Generated {num_responses} responses from {len(self.models)} models."

        )

        return state