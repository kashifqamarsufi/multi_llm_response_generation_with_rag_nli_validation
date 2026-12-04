"""Submit a real browser query to a loopback Gradio dashboard and capture the decision."""
import argparse
import json
import os
from pathlib import Path
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--query", default="What is the capital of France? Answer in one short sentence.")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    from playwright.sync_api import sync_playwright
    from ui.app import create_app, THEME, CSS
    from ui import callbacks
    if callbacks.USE_STUB_PIPELINE or callbacks.RUN_HISTORY:
        raise RuntimeError("Dashboard validation requires a fresh, real pipeline")
    demo = create_app()
    try:
        _, url, _ = demo.launch(server_name="127.0.0.1", share=False, prevent_thread_lock=True,
                                theme=THEME, css=CSS, quiet=True)
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(channel="msedge", headless=True)
            page = browser.new_page(viewport={"width": 1280, "height": 900})
            page.goto(url, wait_until="domcontentloaded", timeout=90000)
            page.get_by_placeholder("Ask anything...").fill(args.query, timeout=90000)
            start = time.monotonic()
            page.get_by_role("button", name="Run Pipeline", exact=True).click()
            while not callbacks.RUN_HISTORY and time.monotonic() - start < 2400:
                page.wait_for_timeout(2000)
            if not callbacks.RUN_HISTORY:
                raise TimeoutError("Dashboard produced no terminal history record")
            entry = callbacks.RUN_HISTORY[-1]
            (args.out / "history.json").write_text(json.dumps(entry, indent=2, allow_nan=False), encoding="utf-8")
            if entry["status"] == "ERROR":
                raise RuntimeError(str(entry["logs"]))
            response = page.get_by_role("textbox", name="Final Response", exact=True)
            decision = page.get_by_role("textbox", name="Decision", exact=True)
            response.wait_for()
            until = time.monotonic() + 120
            while time.monotonic() < until and decision.input_value() != entry["decision"]["action"]:
                page.wait_for_timeout(1000)
            screen = {"query": args.query, "elapsed_seconds": time.monotonic() - start,
                      "response": response.input_value(), "decision": decision.input_value(),
                      "status": entry["status"], "attempts": len(entry["history"]),
                      "model_responses": [{m: len(v) for m, v in a["responses"].items()} for a in entry["history"]],
                      "num_predict": os.environ.get("RAG_NLI_DASHBOARD_NUM_PREDICT")}
            (args.out / "browser.json").write_text(json.dumps(screen, indent=2), encoding="utf-8")
            page.screenshot(path=args.out / "dashboard.png")
            if screen["response"] != entry["response"] or screen["decision"] != entry["decision"]["action"]:
                raise RuntimeError("Browser output disagrees with the completed pipeline")
            if not any(set(a) == {"tinyllama", "mistral", "phi3"} for a in screen["model_responses"]):
                raise RuntimeError("Dashboard received no complete three-generator attempt")
            browser.close()
    finally:
        demo.close()


if __name__ == "__main__":
    main()
