Multi-LLM Response Generation with RAG-NLI Validation

Overview
This project presents a multi-stage response verification framework designed to improve the factual reliability of Large Language Model (LLM) responses. The framework integrates TinyLlama, Mistral, and Phi-3, hosted locally using Ollama, along with Sentence Transformers for semantic similarity, DeBERTa-v3-base-mnli-fever-anli for Natural Language Inference (NLI), spaCy for entity validation, and XGBoost as the final decision engine.

The project is an experimental evaluation framework that compares the factual accuracy and hallucination resistance of the proposed system against the individual LLMs.

The dashboard and the experimental runner have different generation and decision paths. See [local validation](docs/local_validation.md) for the measured scope, commands and current limitations.

Framework Architecture
The proposed framework consists of four major stages:

1. Response Diversification
- A user query is provided to the system.
- Multiple responses are generated in parallel by each LLM (TinyLlama, Mistral, and Phi-3) using a temperature of 0.8.
- The sampling temperature encourages variation between candidates.

2. Consensus-Based Selection
- Generated responses are analyzed for semantic similarity.
- A Self-Consistency Score is computed for each model.
- The most representative response from each LLM is selected.
- Selected responses are combined through Semantic Fusion to produce a single consensus response.

3. Fact Validation
- The consensus response is validated against retrieved evidence using Retrieval-Augmented Generation (RAG).
- Two complementary validation techniques are applied:
  - Natural Language Inference (NLI) to measure entailment, contradiction, and neutrality.
  - Entity matching using spaCy when available, plus a separate number matcher.
- The validation outputs are combined into a numerical feature vector representing factual reliability.

4. Reliability Decision
- The feature vector is passed to an XGBoost classifier.
- The classifier decides whether to accept the response or trigger regeneration.
- If the response is rejected, the framework performs feedback-based regeneration until its configured attempt limit (three attempts by default in the pipeline and two in the dashboard).
- If verification still fails, the response is returned with a FLAG status.

Technologies Used
- Python
- Ollama
- TinyLlama
- Mistral
- Phi-3
- Sentence Transformers (all-MiniLM-L6-v2)
- DeBERTa-v3-base-mnli-fever-anli
- spaCy
- XGBoost
- Gradio

Project Structure
- Response Diversification
- Consensus-Based Selection
- Semantic Fusion
- Retrieval-Augmented Generation (RAG)
- Natural Language Inference (NLI)
- Entity Validation
- Feature Extraction
- XGBoost Decision Engine
- Evaluation Module

How to Run the Project
1. Clone the repository.
2. Create and activate a Python virtual environment.
3. Install the required dependencies:
   pip install -r r.txt
4. From the repository root, run `python -m training.dataset_splitter` and `python -m training.train_xgboost` to build the grouped decision model.
5. Ensure that the Ollama models (TinyLlama, Mistral, and Phi-3) are installed and running locally.
6. Navigate to the `ui` directory and launch the application:
   python app.py
7. Open the displayed local URL in your browser to access the interface.

Evaluation
The existing comparison outputs are historical development artifacts, not evidence of comparative factual accuracy. See [the evaluation caveats](evaluation/results/comparison_existing_pipeline/README.md) and [research protocol](docs/research_protocol.md). The revised research workflow requires real model inference, group-disjoint data, and independently annotated correctness.

The project evaluates the proposed framework against the individual LLMs using multiple factual verification metrics, including semantic similarity, self-consistency, NLI-based validation, entity validation, and overall decision accuracy.
Historical outputs are available in the `evaluation/results` directory. The local validation report records component experiments and the open-ended pilot. Independent review of the pilot outputs is pending.

The [independent review follow-up](docs/review_23a0296.md) records the failure diagnoses, comparative runs and regression replays.

License
This project is intended for research and academic purposes.
