import io
import math
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import networkx as nx
from difflib import SequenceMatcher


def _text_similarity(text1: str, text2: str) -> float:
    """Compute similarity between two texts using difflib SequenceMatcher."""
    if not text1 or not text2:
        return 0.0
    return SequenceMatcher(None, str(text1), str(text2)).ratio()


def build_intra_similarity_graph(entry: Dict[str, Any]):
    """Build graph showing similarity between responses within a single query run.
    
    This shows intra-response similarity: how similar the responses are to each other
    from the same model set.
    """
    if not entry or not entry.get("history"):
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.text(0.5, 0.5, "No intra-response data yet", ha="center", va="center")
        ax.set_axis_off()
        fig.tight_layout()
        return fig

    history = entry.get("history", [])
    if not history or not history[0].get("responses"):
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.text(0.5, 0.5, "No responses to compare", ha="center", va="center")
        ax.set_axis_off()
        fig.tight_layout()
        return fig

    # Get responses from the last attempt
    attempt = history[-1] if history else {}
    responses = attempt.get("responses", [])
    # Get responses from the last attempt and normalize to a list
    if isinstance(responses, dict):
        # convert dict of responses (e.g., by model name) to an ordered list of texts
        responses = list(responses.values())
    
    if len(responses) < 2:
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.text(0.5, 0.5, f"Only {len(responses)} response(s)", ha="center", va="center")
        ax.set_axis_off()
        fig.tight_layout()
        return fig

    # Compute pairwise similarity matrix
    n = len(responses)
    similarity_matrix = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            similarity_matrix[i, j] = _text_similarity(responses[i], responses[j])

    # Plot heatmap
    fig, ax = plt.subplots(figsize=(6, 5))
    image = ax.imshow(similarity_matrix, cmap="RdYlGn", vmin=0, vmax=1)
    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels([f"R{i+1}" for i in range(n)], fontsize=10)
    ax.set_yticklabels([f"R{i+1}" for i in range(n)], fontsize=10)
    ax.set_title("Intra-Response Similarity (Between Model Responses)")
    
    # Add text annotations
    for i in range(n):
        for j in range(n):
            text = ax.text(j, i, f"{similarity_matrix[i, j]:.2f}",
                          ha="center", va="center", color="black", fontsize=9)
    
    fig.colorbar(image, ax=ax)
    fig.tight_layout()
    return fig


def build_inter_similarity_graph(entry: Dict[str, Any]):
    """Build graph showing similarity between the final response and selected responses.
    
    This shows inter-response similarity: how the synthesized/final response
    compares to the individual selected responses.
    """
    if not entry:
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.text(0.5, 0.5, "No inter-response data yet", ha="center", va="center")
        ax.set_axis_off()
        fig.tight_layout()
        return fig

    history = entry.get("history", [])
    if not history:
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.text(0.5, 0.5, "No synthesis history yet", ha="center", va="center")
        ax.set_axis_off()
        fig.tight_layout()
        return fig

    # Get final response and selected responses from last attempt
    attempt = history[-1] if history else {}
    final_response = attempt.get("fusion", entry.get("response", ""))
    selected = attempt.get("selected", [])

    if not selected or not final_response:
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.text(0.5, 0.5, "No selected responses or final response", ha="center", va="center")
        ax.set_axis_off()
        fig.tight_layout()
        return fig

    # Compute similarity between final response and each selected response
    similarities = [_text_similarity(final_response, resp) for resp in selected]
    
    # Create bar chart
    fig, ax = plt.subplots(figsize=(6, 4))
    colors = ["#2ecc71" if s > 0.5 else "#f39c12" for s in similarities]
    bars = ax.bar([f"Resp {i+1}" for i in range(len(similarities))], similarities, color=colors)
    ax.set_ylabel("Similarity Score", fontsize=10)
    ax.set_xlabel("Selected Response", fontsize=10)
    ax.set_title("Inter-Response Similarity (Final vs Selected)")
    ax.set_ylim([0, 1])
    ax.grid(axis="y", alpha=0.3)
    
    # Add value labels on bars
    for i, (bar, sim) in enumerate(zip(bars, similarities)):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
                f"{sim:.3f}", ha="center", va="bottom", fontsize=9)
    
    fig.tight_layout()
    return fig


def build_feature_heatmap(history: List[Dict[str, Any]]):
    if not history:
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.text(0.5, 0.5, "No history yet", ha="center", va="center")
        ax.set_axis_off()
        fig.tight_layout()
        return fig

    feature_rows = []
    for item in history:
        features = item.get("features") or {}
        numeric_features = {
            str(key): float(value)
            for key, value in features.items()
            if isinstance(value, (int, float))
        }
        feature_rows.append(numeric_features)

    feature_names = sorted({key for row in feature_rows for key in row.keys()})
    if not feature_names:
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.text(0.5, 0.5, "No numeric features yet", ha="center", va="center")
        ax.set_axis_off()
        fig.tight_layout()
        return fig

    matrix = np.array(
        [[row.get(name, 0.0) for name in feature_names] for row in feature_rows],
        dtype=float,
    )

    width = max(12, len(feature_names) * 1.8)
    height = max(5, len(history) * 1.0)
    fig, ax = plt.subplots(figsize=(width, height))
    image = ax.imshow(matrix, aspect="auto", cmap="viridis", interpolation="nearest")

    ax.set_xticks(range(len(feature_names)))
    ax.set_xticklabels(feature_names, rotation=90, fontsize=12)
    ax.set_yticks(range(len(history)))
    ax.set_yticklabels([f"Run {i + 1}" for i in range(len(history))], fontsize=12)
    ax.set_title("Feature Heatmap from First to Latest Run", fontsize=15)
    ax.tick_params(axis="both", labelsize=12)

    ax.set_xticks(np.arange(-0.5, len(feature_names), 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(history), 1), minor=True)
    ax.grid(which="minor", color="white", linestyle='-', linewidth=0.6, alpha=0.8)
    ax.tick_params(which="minor", bottom=False, left=False)

    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            val = matrix[i, j]
            text_color = "black" if val < 0.6 else "white"
            ax.text(j, i, f"{val:.2f}", ha="center", va="center", color=text_color, fontsize=11)

    cbar = fig.colorbar(image, ax=ax, shrink=0.9, pad=0.03)
    cbar.ax.tick_params(labelsize=11)
    cbar.set_label("Feature Value", fontsize=12)
    fig.tight_layout()
    return fig


def build_timeline_plot(history: List[Dict[str, Any]]):
    if not history:
        fig, ax = plt.subplots(figsize=(6, 3))
        ax.text(0.5, 0.5, "No execution history yet", ha="center", va="center")
        ax.set_axis_off()
        fig.tight_layout()
        return fig

    execution_times = [item.get("execution_time", 0.0) for item in history]
    labels = [f"Run {i + 1}" for i in range(len(history))]

    fig, ax = plt.subplots(figsize=(6, 3.2))
    ax.plot(range(1, len(execution_times) + 1), execution_times, marker="o", color="#2563eb")
    ax.set_title("Execution Time Across Runs")
    ax.set_xlabel("Run")
    ax.set_ylabel("Seconds")
    ax.grid(True, alpha=0.25)
    ax.set_xticks(range(1, len(labels) + 1))
    ax.set_xticklabels(labels, rotation=30)
    fig.tight_layout()
    return fig


def fig_to_bytes(fig):
    """Return a PIL.Image.Image converted from the Matplotlib figure.

    Gradio accepts PIL images or numpy arrays for Image components. Returning
    a PIL Image fixes issues where raw bytes were rejected.
    """
    from PIL import Image

    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", dpi=140, bbox_inches="tight")
    buffer.seek(0)
    with Image.open(buffer) as image:
        result = image.convert("RGBA")
    buffer.close()
    plt.close(fig)
    return result


def build_similarity_heatmap(entry: Dict[str, Any]):
    """Build semantic similarity heatmap from validation results."""
    if not entry:
        fig, ax = plt.subplots(figsize=(6, 5))
        ax.text(0.5, 0.5, "No validation data yet", ha="center", va="center")
        ax.set_axis_off()
        fig.tight_layout()
        return fig

    validation = entry.get("validation", {})
    if not validation:
        fig, ax = plt.subplots(figsize=(6, 5))
        ax.text(0.5, 0.5, "No validation data", ha="center", va="center")
        ax.set_axis_off()
        fig.tight_layout()
        return fig
    
    # Try to extract NLI scores first
    nli_scores = validation.get("nli_scores", {})
    if isinstance(nli_scores, dict) and len(nli_scores) > 0:
        labels = list(nli_scores.keys())
        values = list(nli_scores.values())
        if len(values) > 0:
            # Create a simple heatmap from the scores
            matrix = np.array([values])
            fig, ax = plt.subplots(figsize=(6, 2))
            im = ax.imshow(matrix, cmap="RdYlGn", aspect="auto", vmin=0, vmax=1)
            ax.set_xticks(range(len(labels)))
            ax.set_xticklabels(labels, fontsize=9)
            ax.set_yticks([0])
            ax.set_yticklabels(["Score"])
            ax.set_title("Validation Scores Heatmap (NLI)")
            for i, val in enumerate(values):
                ax.text(i, 0, f"{val:.2f}", ha="center", va="center", color="black", fontweight="bold")
            fig.colorbar(im, ax=ax)
            fig.tight_layout()
            return fig
    
    # Fall back to entailment, neutral, contradiction if available from validation
    key_names = ["entailment", "neutral", "contradiction"]
    scores = [validation.get(k, 0.0) for k in key_names]
    if any(s != 0.0 for s in scores):
        matrix = np.array([scores])
        fig, ax = plt.subplots(figsize=(6, 2))
        im = ax.imshow(matrix, cmap="RdYlGn", aspect="auto", vmin=0, vmax=1)
        ax.set_xticks(range(len(key_names)))
        ax.set_xticklabels(key_names, fontsize=9)
        ax.set_yticks([0])
        ax.set_yticklabels(["Score"])
        ax.set_title("Validation Scores Heatmap")
        for i, val in enumerate(scores):
            ax.text(i, 0, f"{val:.2f}", ha="center", va="center", color="black", fontweight="bold")
        fig.colorbar(im, ax=ax)
        fig.tight_layout()
        return fig
    
    # Fallback
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.text(0.5, 0.5, "No validation scores available", ha="center", va="center")
    ax.set_axis_off()
    fig.tight_layout()
    return fig


def build_self_consistency_bar(entry: Dict[str, Any]):
    """Build self-consistency scores bar chart."""
    if not entry:
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.text(0.5, 0.5, "No consistency data yet", ha="center", va="center")
        ax.set_axis_off()
        fig.tight_layout()
        return fig

    validation = entry.get("validation", {})
    consistency = validation.get("self_consistency", {})

    # If validation provides per-model consistency, use it
    if isinstance(consistency, dict) and len(consistency) > 0:
        models = list(consistency.keys())
        scores = [float(consistency[m]) for m in models]

        fig, ax = plt.subplots(figsize=(6, 4))
        colors = ["#2ecc71" if s > 0.7 else "#f39c12" if s > 0.5 else "#e74c3c" for s in scores]
        bars = ax.bar(models, scores, color=colors, edgecolor="black", linewidth=1.5)
        ax.set_ylabel("Consistency Score", fontsize=10)
        ax.set_title("Self-Consistency per Model")
        ax.set_ylim([0, 1])
        ax.grid(axis="y", alpha=0.3)

        for bar, score in zip(bars, scores):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
                   f"{score:.3f}", ha="center", va="bottom", fontsize=9)

        fig.tight_layout()
        return fig

    # Fallback: compute per-model average similarity from last run's responses
    history = entry.get("history", [])
    if history and history[-1].get("responses"):
        last_responses = history[-1].get("responses")
        if isinstance(last_responses, dict):
            model_names = []
            model_scores = []
            try:
                from analysis.similarity import average_similarity
            except Exception:
                average_similarity = None

            for model, resp_list in last_responses.items():
                if isinstance(resp_list, (list, tuple)) and len(resp_list) > 0:
                    if average_similarity is not None and len(resp_list) > 1:
                        score = float(np.mean(average_similarity(resp_list))) if callable(average_similarity) else 0.0
                    else:
                        # fallback: compute pairwise mean using text similarity
                        sims = []
                        n = len(resp_list)
                        for i in range(n):
                            for j in range(i + 1, n):
                                sims.append(_text_similarity(resp_list[i], resp_list[j]))
                        score = float(np.mean(sims)) if sims else 0.0
                    model_names.append(model)
                    model_scores.append(score)

            if model_names:
                fig, ax = plt.subplots(figsize=(6, 4))
                colors = ["#2ecc71" if s > 0.7 else "#f39c12" if s > 0.5 else "#e74c3c" for s in model_scores]
                bars = ax.bar(model_names, model_scores, color=colors, edgecolor="black", linewidth=1.5)
                ax.set_ylabel("Consistency Score", fontsize=10)
                ax.set_title("Self-Consistency per Model (Computed)")
                ax.set_ylim([0, 1])
                ax.grid(axis="y", alpha=0.3)
                for bar, score in zip(bars, model_scores):
                    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
                           f"{score:.3f}", ha="center", va="bottom", fontsize=9)
                fig.tight_layout()
                return fig

    # Try to fall back to features if available (single combined score)
    features = entry.get("features", {})
    if "self_consistency" in features:
        consistency_score = features["self_consistency"]
        fig, ax = plt.subplots(figsize=(6, 4))
        color = "#2ecc71" if consistency_score > 0.7 else "#f39c12" if consistency_score > 0.5 else "#e74c3c"
        bar = ax.bar(["Consistency"], [consistency_score], color=color, edgecolor="black", linewidth=1.5)
        ax.set_ylabel("Score", fontsize=10)
        ax.set_title("Self-Consistency Score")
        ax.set_ylim([0, 1])
        ax.grid(axis="y", alpha=0.3)
        ax.text(0, consistency_score + 0.02, f"{consistency_score:.3f}", ha="center", va="bottom", fontsize=9)
        fig.tight_layout()
        return fig
    
    # Fallback
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.text(0.5, 0.5, "No consistency scores available", ha="center", va="center")
    ax.set_axis_off()
    fig.tight_layout()
    return fig


def build_similarity_network(entry: Dict[str, Any]):
    """Build one or more LLM response similarity matrices.

    If `responses` is a dict mapping model->list[str], render a separate
    similarity matrix for each model (one subplot per model). Otherwise,
    fall back to the single-matrix behavior.
    """
    if not entry or not entry.get("history"):
        fig, ax = plt.subplots(figsize=(6, 5))
        ax.text(0.5, 0.5, "No response data yet", ha="center", va="center")
        ax.set_axis_off()
        fig.tight_layout()
        return fig

    history = entry.get("history", [])
    if not history or not history[-1].get("responses"):
        fig, ax = plt.subplots(figsize=(6, 5))
        ax.text(0.5, 0.5, "Insufficient response data", ha="center", va="center")
        ax.set_axis_off()
        fig.tight_layout()
        return fig

    responses = history[-1].get("responses", [])

    # If responses are provided per-model (dict), create a subplot per model
    if isinstance(responses, dict):
        models = list(responses.keys())
        # Only include models that have at least 2 responses
        model_items = [(m, responses[m]) for m in models if isinstance(responses[m], (list, tuple)) and len(responses[m]) >= 2]
        if not model_items:
            fig, ax = plt.subplots(figsize=(6, 4))
            ax.text(0.5, 0.5, "No models with multiple responses to compare", ha="center", va="center")
            ax.set_axis_off()
            fig.tight_layout()
            return fig

        n_models = len(model_items)
        cols = min(3, n_models)
        rows = math.ceil(n_models / cols)
        fig, axes = plt.subplots(rows, cols, figsize=(6 * cols, 5 * rows))
        if rows * cols == 1:
            axes = np.array([[axes]])
        axes = np.atleast_2d(axes)

        try:
            from analysis.similarity import similarity_matrix as compute_similarity_matrix
        except Exception:
            compute_similarity_matrix = None

        for idx, (model_name, resp_list) in enumerate(model_items):
            r = idx // cols
            c = idx % cols
            ax = axes[r, c]

            # compute similarity
            if compute_similarity_matrix is not None:
                sim = compute_similarity_matrix(resp_list)
            else:
                n = len(resp_list)
                sim = np.zeros((n, n))
                for i in range(n):
                    for j in range(n):
                        sim[i, j] = _text_similarity(resp_list[i], resp_list[j])

            n = sim.shape[0]
            labels = [f"R{i+1}" for i in range(n)]

            im = ax.imshow(sim, cmap="RdYlGn", vmin=0, vmax=1, interpolation="nearest")
            ax.set_xticks(range(n))
            ax.set_yticks(range(n))
            ax.set_xticklabels(labels, fontsize=10)
            ax.set_yticklabels(labels, fontsize=10)
            ax.set_title(f"{model_name} Response Similarity")

            # grid lines between cells
            ax.set_xticks(np.arange(-0.5, n, 1), minor=True)
            ax.set_yticks(np.arange(-0.5, n, 1), minor=True)
            ax.grid(which="minor", color="white", linestyle='-', linewidth=0.6, alpha=0.8)

            # annotate
            for i in range(n):
                for j in range(n):
                    val = sim[i, j]
                    txt_color = "black" if val < 0.6 else "white"
                    ax.text(j, i, f"{val:.2f}", ha="center", va="center", color=txt_color, fontsize=9)

            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

        # Turn off unused axes
        total_axes = rows * cols
        for extra in range(len(model_items), total_axes):
            r = extra // cols
            c = extra % cols
            axes[r, c].axis("off")

        fig.tight_layout()
        return fig

    # Fallback: responses is a simple list
    flat_responses = responses if isinstance(responses, (list, tuple)) else list(responses)
    if len(flat_responses) < 2:
        fig, ax = plt.subplots(figsize=(6, 5))
        ax.text(0.5, 0.5, f"Only {len(flat_responses)} response(s)", ha="center", va="center")
        ax.set_axis_off()
        fig.tight_layout()
        return fig

    try:
        from analysis.similarity import similarity_matrix as compute_similarity_matrix
        sim_matrix = compute_similarity_matrix(flat_responses)
    except Exception:
        n = len(flat_responses)
        sim_matrix = np.zeros((n, n))
        for i in range(n):
            for j in range(n):
                sim_matrix[i, j] = _text_similarity(flat_responses[i], flat_responses[j])

    n = len(flat_responses)
    labels = [f"R{i+1}" for i in range(n)]
    fig, ax = plt.subplots(figsize=(7, 6))
    image = ax.imshow(sim_matrix, cmap="RdYlGn", vmin=0, vmax=1, interpolation="nearest")
    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(labels, fontsize=11, fontweight="bold")
    ax.set_yticklabels(labels, fontsize=11, fontweight="bold")
    ax.set_title("LLM Response Similarity Matrix", fontsize=12, fontweight="bold")
    for i in range(n):
        for j in range(n):
            score = sim_matrix[i, j]
            text_color = "black" if score < 0.6 else "white"
            ax.text(j, i, f"{score:.2f}", ha="center", va="center", color=text_color, fontsize=10, fontweight="bold")
    fig.colorbar(image, ax=ax, label="Similarity")
    fig.tight_layout()
    return fig


def build_feedback_display(entry: Dict[str, Any]) -> str:
    """Generate feedback text based on validation results."""
    if not entry:
        return "No entry data available."
    
    try:
        from synthesis.feedback_generator import FeedbackGenerator
        
        validation = entry.get("validation", {})
        feedback_gen = FeedbackGenerator()
        
        consensus_score = validation.get("consensus_score", 0.5)
        nli_scores = validation.get("nli_scores", {"entailment": 0.5, "neutral": 0.3, "contradiction": 0.2})
        retrieval_confidence = validation.get("retrieval_confidence", 0.7)
        self_consistency = validation.get("self_consistency", {})
        
        feedback_result = feedback_gen.generate(
            consensus_score=consensus_score,
            nli_scores=nli_scores,
            retrieval_confidence=retrieval_confidence,
            self_consistency_scores=self_consistency
        )
        
        if isinstance(feedback_result, dict):
            feedback_list = feedback_result.get("feedback_list", [])
            return "\n".join(feedback_list) if feedback_list else "No feedback available."
        else:
            return str(feedback_result)
    except Exception as e:
        return f"Feedback generation error: {e}"
