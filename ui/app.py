import gradio as gr
import socket
import os

try:
    from .callbacks import refresh_dashboard, refresh_dashboard_with_timer, run_pipeline_with_timeout
except Exception:
    from callbacks import refresh_dashboard, refresh_dashboard_with_timer, run_pipeline_with_timeout

# Visual styling: formal black background with orange outlines
CSS = """
body { background: #000000; color: #ffffff; }
.gradio-container { background: #000000; }
.gr-button { border: 2px solid #ff7f11 !important; color: #ff7f11 !important; background: transparent !important; }
.gr-box { border: 2px solid #ff7f11 !important; padding: 8px; border-radius: 8px; }
.gr-textbox, .gr-json, .gr-number { background: #0b0b0b !important; color: #ffffff !important; border: 1px solid #333333 !important; }
"""

THEME = gr.themes.Soft(primary_hue="orange")


def create_app() -> gr.Blocks:
    with gr.Blocks(title="Multi-LLM Response Generation with RAG-NLI Validation") as demo:
        gr.Markdown(
            """
# Multi-LLM Response Generation with RAG-NLI Validation

Final Year Project Dashboard
"""
        )
        

        with gr.Row():
            query = gr.Textbox(label="Enter Query", placeholder="Ask anything...", lines=3, scale=8)
            submit = gr.Button("Run Pipeline", variant="primary", scale=2)
            timer_text = gr.Textbox(label="Elapsed", value="00:00", lines=1, scale=1, interactive=False)

        with gr.Row():
            final_response = gr.Textbox(label="Final Response", lines=10)

        with gr.Accordion("Decision Engine", open=True):
            with gr.Row():
                decision = gr.Textbox(label="Decision")
                probability = gr.Number(label="Acceptance Probability")

        with gr.Accordion("Validation", open=False):
            validation_json = gr.JSON(label="Validation")

        with gr.Accordion("Feature Vector", open=False):
            feature_json = gr.JSON(label="Feature Vector")

        with gr.Accordion("Run History", open=False):
            history = gr.JSON(label="Pipeline History")

        gr.Markdown("## Visualizations & Analysis")
        with gr.Row():
            heatmap_image = gr.Image(label="Feature Heatmap Across Runs", type="pil", scale=2)
            timeline_image = gr.Image(label="Execution Timeline", type="pil")
        with gr.Row():
            intra_sim_image = gr.Image(label="Intra-Response Similarity", type="pil")
            sim_heatmap_image = gr.Image(label="Validation Scores Heatmap", type="pil")
        with gr.Row():
            consistency_image = gr.Image(label="Self-Consistency per Model", type="pil")
            network_image = gr.Image(label="LLM Response Similarity Matrix", type="pil")
        
        gr.Markdown("## Feedback & Recommendations")
        feedback_text = gr.Textbox(label="Feedback", lines=6, interactive=False)

        submit.click(
            fn=run_pipeline_with_timeout,
            inputs=query,
            outputs=[
                final_response,
                decision,
                probability,
                validation_json,
                feature_json,
                history,
                heatmap_image,
                timeline_image,
                intra_sim_image,
                sim_heatmap_image,
                consistency_image,
                network_image,
                feedback_text,
                timer_text,
            ],
        )

        demo.load(fn=refresh_dashboard_with_timer, inputs=None, outputs=[
            final_response,
            decision,
            probability,
            validation_json,
            feature_json,
            history,
            heatmap_image,
            timeline_image,
            intra_sim_image,
            sim_heatmap_image,
            consistency_image,
            network_image,
            feedback_text,
            timer_text,
        ])

        rendered_count = gr.State(-1)

        def refresh_changed(count):
            from ui.callbacks import RUN_HISTORY, format_elapsed_time
            current = len(RUN_HISTORY)
            if current == count:
                return (*[gr.skip() for _ in range(13)], format_elapsed_time(), current)
            return (*refresh_dashboard_with_timer(), current)

        timer = gr.Timer(1.0)
        timer.tick(
            fn=refresh_changed,
            inputs=rendered_count,
            outputs=[
                final_response,
                decision,
                probability,
                validation_json,
                feature_json,
                history,
                heatmap_image,
                timeline_image,
                intra_sim_image,
                sim_heatmap_image,
                consistency_image,
                network_image,
                feedback_text,
                timer_text,
                rendered_count,
            ],
        )

        demo.queue(default_concurrency_limit=1, max_size=5)

    return demo


def _choose_port(preferred: int = 7865) -> int:
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        s.bind(("0.0.0.0", preferred))
        s.listen(1)
        port = preferred
    except OSError:
        # preferred unavailable â€” request an ephemeral port from the OS
        s_ep = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        s_ep.bind(("0.0.0.0", 0))
        port = s_ep.getsockname()[1]
        s_ep.close()
    finally:
        s.close()
    return port


if __name__ == "__main__":
    demo = create_app()
    preferred = int(os.environ.get("GRADIO_SERVER_PORT", 7865))
    port = _choose_port(preferred)
    if port != preferred:
        print(f"Preferred port {preferred} unavailable, using {port}")
    demo.launch(theme=THEME, css=CSS, server_name="0.0.0.0", share=False, server_port=port)
