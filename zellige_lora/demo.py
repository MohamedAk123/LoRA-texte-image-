"""Gradio demonstration: fixed-seed comparison and adjustable LoRA strength."""
import argparse
from pathlib import Path

from .common import read_json
from .inference import check_adapter, load_pipeline, render


def build_demo(study, adapter):
    import gradio as gr
    config = read_json(Path(study) / "experiment.json")
    check_adapter(adapter, config)
    pipeline = load_pipeline(config)
    pipeline.load_lora_weights(str(adapter), adapter_name="zellige")

    def compare(prompt, strength, seed):
        if not prompt.strip():
            raise gr.Error("Saisir une description de l'image.")
        pipeline.disable_lora()
        try:
            before, time_before, filtered_before = render(pipeline, prompt, seed, config)
        finally:
            pipeline.enable_lora()
        pipeline.set_adapters("zellige", adapter_weights=float(strength))
        after, time_after, filtered_after = render(pipeline, prompt, seed, config)
        status = f"Même prompt et même graine ({int(seed)}). Avant : {time_before:.1f} s ; après : {time_after:.1f} s."
        if filtered_before or filtered_after:
            status += " Une image a été filtrée par le modèle."
        return before, after, status

    with gr.Blocks(title="Zellige marocain · LoRA", analytics_enabled=False) as demo:
        gr.Markdown("# Zellige marocain\nComparez le modèle de base et son adaptation au zellige avec la même description.")
        prompt = gr.Textbox(label="Description (anglais conseillé pour ce modèle)", value="A close-up photograph of Moroccan zellige, blue and white geometric ceramic mosaic, front view.")
        with gr.Row():
            strength = gr.Slider(0, 1.5, value=1.0, step=0.05, label="Intensité LoRA")
            seed = gr.Number(value=123, precision=0, minimum=0, maximum=2**32 - 1, label="Graine aléatoire")
        button = gr.Button("Comparer avant / après", variant="primary")
        with gr.Row():
            before = gr.Image(label="Modèle de base", type="pil")
            after = gr.Image(label="Avec LoRA", type="pil")
        status = gr.Textbox(label="Comparaison", interactive=False)
        button.click(compare, [prompt, strength, seed], [before, after, status], concurrency_limit=1)
    return demo


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", default="runs/study")
    parser.add_argument("--adapter", required=True)
    args = parser.parse_args()
    build_demo(args.study, args.adapter).queue().launch(server_name="127.0.0.1", share=False)


if __name__ == "__main__":
    main()
