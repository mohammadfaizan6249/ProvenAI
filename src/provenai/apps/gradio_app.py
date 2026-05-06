"""Gradio demo for quick inspection of ProvenAI outputs."""

from __future__ import annotations

from pathlib import Path

from provenai.apps.report_data import load_latest_reports
from provenai.config.settings import load_settings


def build_demo():
    """Build the Gradio demo UI."""
    import gradio as gr

    settings = load_settings()
    reports_dir = Path(settings["paths"]["reports_dir"])

    def load_summary():
        reports = load_latest_reports(reports_dir)
        phase3 = reports["phase3"]
        phase4 = reports["phase4"]
        phase5 = reports["phase5"]
        phase6 = reports["phase6"]

        question = phase3["question"] if phase3 else "No Phase 3 report found."
        answer = phase3["final_answer"] if phase3 else "Run Phase 3 first."
        audit = (
            f"Verdict: {phase4['verdict']} | Semantic F1: {phase4['metrics']['semantic_f1']:.4f}"
            if phase4
            else "Run Phase 4 first."
        )
        ablation = (
            ", ".join(f"{k}: {v}" for k, v in phase5["summary"]["verdict_counts"].items())
            if phase5
            else "Run Phase 5 first."
        )
        evaluation = (
            f"Examples: {phase6['aggregate']['examples']} | Accuracy: {phase6['aggregate']['answer_accuracy']:.4f}"
            if phase6
            else "Run Phase 6 first."
        )
        return question, answer, audit, ablation, evaluation

    with gr.Blocks(title="ProvenAI Demo") as demo:
        gr.Markdown("# ProvenAI Demo")
        gr.Markdown("Quick view of the latest answer, attribution audit, ablation summary, and evaluation metrics.")

        question = gr.Textbox(label="Question", lines=2)
        answer = gr.Textbox(label="Final Answer", lines=4)
        audit = gr.Textbox(label="Audit Summary", lines=2)
        ablation = gr.Textbox(label="Ablation Summary", lines=3)
        evaluation = gr.Textbox(label="Evaluation Summary", lines=2)

        refresh = gr.Button("Refresh Latest Reports")
        refresh.click(load_summary, outputs=[question, answer, audit, ablation, evaluation])
        demo.load(load_summary, outputs=[question, answer, audit, ablation, evaluation])

    return demo


def main() -> None:
    """Launch the Gradio demo."""
    demo = build_demo()
    demo.launch()


if __name__ == "__main__":
    main()
