import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import gradio as gr

import config as cfg
from inference import SketchToFacePipeline


_pipeline: SketchToFacePipeline | None = None


def get_pipeline() -> SketchToFacePipeline:
    global _pipeline
    if _pipeline is None:
        _pipeline = SketchToFacePipeline()
    return _pipeline


def run_pipeline(sketch_img, noise_scale: float):
    if sketch_img is None:
        return None, None, "Upload a sketch image."
    pipe = get_pipeline()
    scale = float(noise_scale) if noise_scale is not None else pipe.whale_noise_scale
    vae_img, out_img = pipe.generate_from_pil(sketch_img, whale_noise_scale=scale)
    meta = (
        f"Whale-tuned default scale: {pipe.whale_noise_scale:.4f} "
        f"(from {cfg.WHALE_PARAMS_JSON.name} if present). "
        f"Slider uses: {scale:.4f}."
    )
    return vae_img, out_img, meta


def build_demo() -> gr.Blocks:
    default_scale = cfg.load_whale_noise_scale()
    with gr.Blocks(title="Sketch-to-Face: VAE + Latent DDPM + WOA") as demo:
        gr.Markdown(
            "## Sketch-to-face synthesis\n"
            "**Pipeline:** sketch preprocessing → Residual VAE encoder → latent DDPM refinement "
            f"→ VAE decoder.\n\n"
            "**Whale optimization** tunes the latent *forward noise scale* (slider); "
            "run `python optimize_beta.py` to write `{cfg.WHALE_PARAMS_JSON}`."
        )
        with gr.Row():
            inp = gr.Image(type="pil", label="Upload sketch")
            noise = gr.Slider(
                cfg.WOA_NOISE_SCALE_LOW,
                cfg.WOA_NOISE_SCALE_HIGH,
                value=default_scale,
                step=0.02,
                label="Latent noise scale (WOA parameter)",
            )
        with gr.Row():
            vae_out = gr.Image(type="pil", label="VAE reconstruction")
            ddpm_out = gr.Image(type="pil", label="VAE + latent DDPM")
        status = gr.Textbox(label="Status", interactive=False)
        btn = gr.Button("Generate", variant="primary")
        btn.click(fn=run_pipeline, inputs=[inp, noise], outputs=[vae_out, ddpm_out, status])
    return demo


if __name__ == "__main__":
    build_demo().launch()
