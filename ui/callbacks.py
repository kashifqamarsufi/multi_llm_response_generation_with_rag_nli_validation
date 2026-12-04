import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, TimeoutError
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ui.visuals import (
    build_feature_heatmap,
    build_timeline_plot,
    build_intra_similarity_graph,
    build_similarity_heatmap,
    build_self_consistency_bar,
    build_similarity_network,
    build_feedback_display,
    fig_to_bytes,
)

PIPELINE_TIMEOUT_SECONDS = None
# To avoid long blocking during development we provide a quick-stub mode.
USE_STUB_PIPELINE = False
_EXECUTOR = ThreadPoolExecutor(max_workers=1)
RUN_HISTORY: List[Dict[str, Any]] = []
_ACTIVE_RUNS: Dict[str, threading.Thread] = {}
RUN_START_TIME: Optional[float] = None


def get_pipeline():
    from pipeline import Pipeline

    return Pipeline(max_attempts=2, use_decision_engine=True)


def _prepare_run_entry(query: str, result: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "query": query,
        "status": result.get("status", "UNKNOWN"),
        "response": result.get("response", ""),
        "decision": result.get("decision", {}),
        "validation": result.get("validation", {}),
        "features": result.get("features", {}),
        "history": result.get("history", []),
        "logs": result.get("logs", []),
        "summary": result.get("summary", {}),
        "execution_time": result.get("execution_time", 0.0),
    }


def format_elapsed_time() -> str:
    if RUN_START_TIME is None:
        return "00:00"
    elapsed = int(time.time() - RUN_START_TIME)
    minutes, seconds = divmod(elapsed, 60)
    return f"{minutes:02d}:{seconds:02d}"


def refresh_dashboard_with_timer():
    outputs = list(refresh_dashboard())
    outputs.append(format_elapsed_time())
    return tuple(outputs)


def _run_pipeline_impl(query: str):
    # If stub mode enabled, return a fast, deterministic response
    if USE_STUB_PIPELINE:
        entry = _prepare_run_entry(query, {
            "status": "STUBBED",
            "query": query,
            "response": "(stub) Pipeline execution disabled to avoid latency.",
            "retrieved_context": "",
            "validation": {},
            "features": {},
            "history": [],
            "logs": ["stubbed-run"],
            "summary": {},
            "execution_time": 0.0,
        })
    else:
        try:
            pipeline = get_pipeline()
            result = pipeline.run(query)
        except Exception as exc:
            result = {"status": "ERROR", "response": "", "decision": {"action": "ERROR"},
                      "logs": [f"{type(exc).__name__}: {exc}"]}
        entry = _prepare_run_entry(query, result)
    RUN_HISTORY.append(entry)

    return (
        entry.get("response", ""),
        entry.get("decision", {}).get("action", ""),
        entry.get("decision", {}).get("accept_probability", 0.0),
        entry.get("validation", {}),
        entry.get("features", {}),
        RUN_HISTORY,
        None,
        None,
        None,
        None,
        None,
        None,
        build_feedback_display(entry),
    )


def run_pipeline_with_timeout(query: str):
    global RUN_START_TIME
    RUN_START_TIME = time.time()

    # Return immediately so Gradio shows the initial response while the pipeline
    # runs in the background. The dashboard will refresh afterward through
    # refresh_dashboard() using the latest history entry.
    if RUN_HISTORY and RUN_HISTORY[-1].get("query") == query:
        latest = RUN_HISTORY[-1]
        return (
            latest.get("response", "Starting pipeline..."),
            latest.get("decision", {}).get("action", ""),
            latest.get("decision", {}).get("accept_probability", 0.0),
            latest.get("validation", {}),
            latest.get("features", {}),
            RUN_HISTORY,
            None,
            None,
            None,
            None,
            None,
            None,
            build_feedback_display(latest),
            format_elapsed_time(),
        )

    placeholder = (
        "Starting pipeline...",
        "",
        0.0,
        {},
        {},
        RUN_HISTORY,
        None,
        None,
        None,
        None,
        None,
        None,
        "Running validation and decision pipeline...",
        format_elapsed_time(),
    )

    future = _EXECUTOR.submit(_run_pipeline_impl, query)
    try:
        return (*future.result(timeout=0), format_elapsed_time())
    except TimeoutError:
        return placeholder
    except BaseException as exc:
        if RUN_HISTORY:
            latest = RUN_HISTORY[-1]
            return (
                latest.get("response", ""),
                latest.get("decision", {}).get("action", ""),
                latest.get("decision", {}).get("accept_probability", 0.0),
                latest.get("validation", {}),
                latest.get("features", {}),
                RUN_HISTORY,
                None,
                None,
                None,
                None,
                None,
                None,
                f"ERROR: {exc}",
                format_elapsed_time(),
            )
        return placeholder


def refresh_dashboard():
    if not RUN_HISTORY:
        return (
            "",
            "",
            0.0,
            {},
            {},
            RUN_HISTORY,
            fig_to_bytes(build_feature_heatmap(RUN_HISTORY)),
            fig_to_bytes(build_timeline_plot(RUN_HISTORY)),
            fig_to_bytes(build_intra_similarity_graph({})),
            fig_to_bytes(build_similarity_heatmap({})),
            fig_to_bytes(build_self_consistency_bar({})),
            fig_to_bytes(build_similarity_network({})),
            "Ready to run a query...",
        )

    latest = RUN_HISTORY[-1]
    heatmap_fig = build_feature_heatmap(RUN_HISTORY)
    timeline_fig = build_timeline_plot(RUN_HISTORY)
    intra_fig = build_intra_similarity_graph(latest)
    sim_heatmap_fig = build_similarity_heatmap(latest)
    consistency_fig = build_self_consistency_bar(latest)
    network_fig = build_similarity_network(latest)
    feedback_text = build_feedback_display(latest)
    return (
        latest.get("response", ""),
        latest.get("decision", {}).get("action", ""),
        latest.get("decision", {}).get("accept_probability", 0.0),
        latest.get("validation", {}),
        latest.get("features", {}),
        RUN_HISTORY,
        fig_to_bytes(heatmap_fig),
        fig_to_bytes(timeline_fig),
        fig_to_bytes(intra_fig),
        fig_to_bytes(sim_heatmap_fig),
        fig_to_bytes(consistency_fig),
        fig_to_bytes(network_fig),
        feedback_text,
    )
