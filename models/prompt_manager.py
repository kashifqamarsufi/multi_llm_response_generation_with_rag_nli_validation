"""
Prompt Manager

Responsible for creating prompts for all LLMs.
"""

class PromptManager:

    def __init__(self):

        self.system_prompt = (
            "You are a knowledgeable AI assistant. "
            "Provide accurate, clear, and concise answers."
        )

    # --------------------------------------------------

    def build_prompt(self, query: str):

        return f"""
{self.system_prompt}

User Query:
{query}

Answer:
"""

    # --------------------------------------------------

    def build_retry_prompt(

        self,

        query,

        previous_response,

        feedback

    ):

        return f"""
{self.system_prompt}

The previous answer was not accepted.

Feedback:
{feedback}

Original Query:
{query}

Previous Response:
{previous_response}

Generate a better answer by addressing the feedback.
"""

    # --------------------------------------------------

    def build_rag_prompt(

        self,

        query,

        retrieved_context

    ):

        return f"""
{self.system_prompt}

Context:
{retrieved_context}

Question:
{query}

Use ONLY the provided context when generating the answer.
"""

    # --------------------------------------------------

    def build_model_prompt(

        self,

        model,

        query

    ):
        """
        Future:
        Different prompt styles
        for different LLMs.
        """

        return self.build_prompt(query)
    