import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

import gradio as gr
import imageio
import numpy as np
import torch
from gradio_client import utils as gradio_client_utils
from gradio_litmodel3d import LitModel3D
from PIL import Image

from trellis.pipelines import TrellisImageTo3DPipeline
from trellis.utils import postprocessing_utils, render_utils


IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
MAX_SEED = np.iinfo(np.int32).max
REPO_ROOT = Path(__file__).resolve().parent
INPUT_DIR = Path(os.environ.get("TRELLIS_INPUT_DIR", REPO_ROOT / "inputs")).resolve()
OUTPUT_DIR = Path(os.environ.get("TRELLIS_OUTPUT_DIR", REPO_ROOT / "outputs")).resolve()
MODEL_REF = os.environ.get("TRELLIS_MODEL", "microsoft/TRELLIS-image-large")

pipeline: TrellisImageTo3DPipeline | None = None


def normalize_boolean_json_schema(schema):
    if isinstance(schema, bool):
        return {}
    if isinstance(schema, dict):
        return {key: normalize_boolean_json_schema(value) for key, value in schema.items()}
    if isinstance(schema, list):
        return [normalize_boolean_json_schema(item) for item in schema]
    return schema


def patch_gradio_schema_converter() -> None:
    original = gradio_client_utils.json_schema_to_python_type
    if getattr(original, "_trellis_bool_schema_patch", False):
        return

    def patched(schema):
        return original(normalize_boolean_json_schema(schema))

    patched._trellis_bool_schema_patch = True
    gradio_client_utils.json_schema_to_python_type = patched


patch_gradio_schema_converter()


def safe_input_path(name: str) -> Path:
    path = (INPUT_DIR / name).resolve()
    if INPUT_DIR not in path.parents or path.suffix.lower() not in IMAGE_EXTENSIONS or not path.is_file():
        raise gr.Error(f"Input is not available: {name}")
    return path


def list_input_files() -> list[str]:
    if not INPUT_DIR.exists():
        INPUT_DIR.mkdir(parents=True, exist_ok=True)
    return sorted(
        path.name
        for path in INPUT_DIR.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )


def refresh_inputs():
    choices = list_input_files()
    previews = [(str(INPUT_DIR / name), name) for name in choices]
    count = len(choices)
    label = f"{count} image{'s' if count != 1 else ''} in {INPUT_DIR}"
    selected = choices[: min(2, len(choices))]
    return gr.update(choices=choices, value=selected), previews, label


def preview_selection(selected):
    names = selected or []
    return [(str(safe_input_path(name)), name) for name in names]


def get_pipeline() -> TrellisImageTo3DPipeline:
    global pipeline
    if pipeline is None:
        if not torch.cuda.is_available():
            raise gr.Error("CUDA GPU is not available inside Docker.")
        pipeline = TrellisImageTo3DPipeline.from_pretrained(MODEL_REF)
        pipeline.cuda()
    return pipeline


def load_images(paths: list[Path]) -> list[Image.Image]:
    return [Image.open(path).convert("RGBA") for path in paths]


def determine_mode(mode: Literal["auto", "single", "multi"], selected_count: int) -> str:
    if mode == "auto":
        return "multi" if selected_count > 1 else "single"
    if mode == "single" and selected_count != 1:
        raise gr.Error("Single mode expects exactly one selected image.")
    if mode == "multi" and selected_count < 2:
        raise gr.Error("Multi mode expects at least two selected images.")
    return mode


def requested_formats(export_glb: bool, export_ply: bool, render_video: bool) -> list[str]:
    formats: list[str] = []
    if export_glb or export_ply or render_video:
        formats.extend(["mesh", "gaussian"])
    if not formats:
        raise gr.Error("Select at least one output.")
    return formats


def save_metadata(output_dir: Path, metadata: dict) -> Path:
    path = output_dir / "metadata.json"
    path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return path


def render_outputs(outputs: dict, output_dir: Path, num_frames: int) -> tuple[str | None, str | None]:
    gaussian_path = None
    mesh_path = None
    if "gaussian" in outputs:
        video = render_utils.render_video(outputs["gaussian"][0], num_frames=num_frames)["color"]
        gaussian_path = str(output_dir / "sample_gaussian.mp4")
        imageio.mimsave(gaussian_path, video, fps=30)
    if "mesh" in outputs:
        video = render_utils.render_video(outputs["mesh"][0], num_frames=num_frames)["normal"]
        mesh_path = str(output_dir / "sample_mesh.mp4")
        imageio.mimsave(mesh_path, video, fps=30)
    return gaussian_path, mesh_path


def run_inference(
    selected,
    mode,
    multi_mode,
    seed,
    randomize_seed,
    ss_steps,
    slat_steps,
    ss_cfg,
    slat_cfg,
    preprocess_image,
    export_glb,
    export_ply,
    render_video,
    video_frames,
    simplify,
    texture_size,
):
    names = selected or []
    if not names:
        raise gr.Error("Select at least one image.")

    run_mode = determine_mode(mode, len(names))
    formats = requested_formats(export_glb, export_ply, render_video)
    final_seed = int(np.random.randint(0, MAX_SEED)) if randomize_seed else int(seed)
    paths = [safe_input_path(name) for name in names]
    images = load_images(paths)
    output_dir = OUTPUT_DIR / datetime.now(timezone.utc).strftime("run-%Y%m%d-%H%M%S")
    output_dir.mkdir(parents=True, exist_ok=True)

    pipe = get_pipeline()
    sampler_args = {
        "sparse_structure_sampler_params": {"steps": int(ss_steps), "cfg_strength": float(ss_cfg)},
        "slat_sampler_params": {"steps": int(slat_steps), "cfg_strength": float(slat_cfg)},
        "formats": formats,
        "preprocess_image": bool(preprocess_image),
    }

    if run_mode == "multi":
        outputs = pipe.run_multi_image(images, seed=final_seed, mode=multi_mode, **sampler_args)
    else:
        outputs = pipe.run(images[0], seed=final_seed, **sampler_args)

    glb_path = None
    ply_path = None
    gaussian_video = None
    mesh_video = None
    written: list[str] = []

    if export_glb:
        glb = postprocessing_utils.to_glb(
            outputs["gaussian"][0],
            outputs["mesh"][0],
            simplify=float(simplify),
            texture_size=int(texture_size),
        )
        glb_path = str(output_dir / "sample.glb")
        glb.export(glb_path)
        written.append(glb_path)

    if export_ply:
        ply_path = str(output_dir / "sample.ply")
        outputs["gaussian"][0].save_ply(ply_path)
        written.append(ply_path)

    if render_video:
        gaussian_video, mesh_video = render_outputs(outputs, output_dir, int(video_frames))
        written.extend(path for path in [gaussian_video, mesh_video] if path)

    metadata_path = save_metadata(
        output_dir,
        {
            "model": MODEL_REF,
            "mode": run_mode,
            "multi_mode": multi_mode if run_mode == "multi" else None,
            "seed": final_seed,
            "inputs": [str(path.relative_to(REPO_ROOT)) if path.is_relative_to(REPO_ROOT) else str(path) for path in paths],
            "formats": formats,
            "sampler": {
                "sparse_structure_steps": int(ss_steps),
                "sparse_structure_cfg": float(ss_cfg),
                "slat_steps": int(slat_steps),
                "slat_cfg": float(slat_cfg),
            },
            "written": written,
        },
    )

    torch.cuda.empty_cache()
    status = f"Complete: {output_dir.relative_to(REPO_ROOT) if output_dir.is_relative_to(REPO_ROOT) else output_dir}"
    return status, glb_path, glb_path, ply_path, gaussian_video, mesh_video, str(metadata_path)


with gr.Blocks(delete_cache=(600, 600), title="TRELLIS Inputs") as demo:
    input_status = gr.Markdown()

    with gr.Row():
        with gr.Column(scale=1):
            refresh_btn = gr.Button("Refresh")
            selected_files = gr.CheckboxGroup(label="Inputs", choices=[], value=[])
            selected_gallery = gr.Gallery(label="Selected", columns=2, height=320, object_fit="contain")

        with gr.Column(scale=1):
            with gr.Row():
                mode = gr.Dropdown(["auto", "single", "multi"], value="auto", label="Mode")
                multi_mode = gr.Dropdown(["stochastic", "multidiffusion"], value="stochastic", label="Multi")
            with gr.Row():
                seed = gr.Number(value=1, precision=0, label="Seed")
                randomize_seed = gr.Checkbox(value=False, label="Random")
            with gr.Row():
                ss_steps = gr.Slider(1, 50, value=12, step=1, label="Shape Steps")
                slat_steps = gr.Slider(1, 50, value=12, step=1, label="Detail Steps")
            with gr.Row():
                ss_cfg = gr.Slider(1.0, 15.0, value=7.5, step=0.5, label="Shape CFG")
                slat_cfg = gr.Slider(1.0, 10.0, value=3.0, step=0.25, label="Detail CFG")
            with gr.Row():
                preprocess_image = gr.Checkbox(value=True, label="Preprocess")
                export_glb = gr.Checkbox(value=True, label="GLB")
                export_ply = gr.Checkbox(value=True, label="PLY")
                render_video = gr.Checkbox(value=True, label="MP4")
            with gr.Row():
                video_frames = gr.Slider(60, 300, value=120, step=30, label="Frames")
                simplify = gr.Slider(0.0, 0.98, value=0.95, step=0.01, label="Simplify")
                texture_size = gr.Dropdown([512, 1024, 2048], value=1024, label="Texture")
            run_btn = gr.Button("Generate", variant="primary")

    with gr.Row():
        model_output = LitModel3D(label="GLB Preview", height=360)
        with gr.Column():
            gaussian_video = gr.Video(label="Gaussian")
            mesh_video = gr.Video(label="Mesh")

    with gr.Row():
        glb_file = gr.File(label="GLB")
        ply_file = gr.File(label="PLY")
        metadata_file = gr.File(label="Metadata")

    refresh_btn.click(refresh_inputs, outputs=[selected_files, selected_gallery, input_status])
    selected_files.change(preview_selection, inputs=[selected_files], outputs=[selected_gallery])
    demo.load(refresh_inputs, outputs=[selected_files, selected_gallery, input_status])
    run_btn.click(
        run_inference,
        inputs=[
            selected_files,
            mode,
            multi_mode,
            seed,
            randomize_seed,
            ss_steps,
            slat_steps,
            ss_cfg,
            slat_cfg,
            preprocess_image,
            export_glb,
            export_ply,
            render_video,
            video_frames,
            simplify,
            texture_size,
        ],
        outputs=[input_status, model_output, glb_file, ply_file, gaussian_video, mesh_video, metadata_file],
    )


if __name__ == "__main__":
    launch_kwargs = {
        "allowed_paths": [str(INPUT_DIR), str(OUTPUT_DIR)],
        "show_api": False,
    }
    if os.environ.get("GRADIO_SERVER_NAME"):
        launch_kwargs["server_name"] = os.environ["GRADIO_SERVER_NAME"]
    if os.environ.get("GRADIO_SERVER_PORT"):
        launch_kwargs["server_port"] = int(os.environ["GRADIO_SERVER_PORT"])
    if os.environ.get("GRADIO_SHARE"):
        launch_kwargs["share"] = os.environ["GRADIO_SHARE"].lower() in {"1", "true", "yes"}
    demo.queue(max_size=4, api_open=False).launch(**launch_kwargs)
