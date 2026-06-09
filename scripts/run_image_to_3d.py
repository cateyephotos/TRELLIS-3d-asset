import argparse
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import imageio
import torch
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from trellis.pipelines import TrellisImageTo3DPipeline
from trellis.utils import postprocessing_utils, render_utils


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run TRELLIS image-to-3D on local image files.")
    parser.add_argument("images", nargs="+", type=Path, help="Input image path(s). Multiple paths default to multi-image mode.")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"), help="Directory for generated assets.")
    parser.add_argument("--model", default=os.getenv("TRELLIS_MODEL", "microsoft/TRELLIS-image-large"), help="Hugging Face model id or local model directory.")
    parser.add_argument("--mode", choices=["auto", "single", "multi"], default="auto", help="Run as one image, multiple views, or infer from image count.")
    parser.add_argument("--multi-mode", choices=["stochastic", "multidiffusion"], default="stochastic", help="Multi-image conditioning algorithm.")
    parser.add_argument("--seed", type=int, default=1, help="Random seed.")
    parser.add_argument("--ss-steps", type=int, default=12, help="Sparse-structure sampler steps.")
    parser.add_argument("--slat-steps", type=int, default=12, help="Structured-latent sampler steps.")
    parser.add_argument("--ss-cfg", type=float, default=7.5, help="Sparse-structure CFG strength.")
    parser.add_argument("--slat-cfg", type=float, default=3.0, help="Structured-latent CFG strength.")
    parser.add_argument("--formats", default="mesh,gaussian", help="Comma-separated outputs to decode: mesh,gaussian,radiance_field.")
    parser.add_argument("--skip-preprocess", action="store_true", help="Use images as-is without TRELLIS background removal/cropping.")
    parser.add_argument("--no-glb", action="store_true", help="Do not export a textured GLB.")
    parser.add_argument("--no-ply", action="store_true", help="Do not export Gaussian PLY.")
    parser.add_argument("--videos", action="store_true", help="Render MP4 turntables for decoded formats.")
    parser.add_argument("--simplify", type=float, default=0.95, help="Triangle simplification ratio used for GLB export.")
    parser.add_argument("--texture-size", type=int, default=1024, help="Texture size used for GLB export.")
    return parser.parse_args()


def load_images(paths: list[Path]) -> list[Image.Image]:
    images = []
    for path in paths:
        if not path.exists():
            raise FileNotFoundError(f"Input image does not exist: {path}")
        images.append(Image.open(path).convert("RGBA"))
    return images


def normalized_formats(raw: str, export_glb: bool, export_ply: bool, render_videos: bool) -> list[str]:
    requested = [item.strip() for item in raw.split(",") if item.strip()]
    valid = {"mesh", "gaussian", "radiance_field"}
    invalid = sorted(set(requested) - valid)
    if invalid:
        raise ValueError(f"Unsupported format(s): {', '.join(invalid)}")

    formats = list(dict.fromkeys(requested))
    if export_glb:
        for required in ("mesh", "gaussian"):
            if required not in formats:
                formats.append(required)
    if export_ply and "gaussian" not in formats:
        formats.append("gaussian")
    if render_videos and not formats:
        formats.extend(["mesh", "gaussian"])
    return formats


def render_videos(outputs: dict, output_dir: Path) -> list[str]:
    written = []
    if "gaussian" in outputs:
        video = render_utils.render_video(outputs["gaussian"][0])["color"]
        path = output_dir / "sample_gaussian.mp4"
        imageio.mimsave(path, video, fps=30)
        written.append(str(path))
    if "radiance_field" in outputs:
        video = render_utils.render_video(outputs["radiance_field"][0])["color"]
        path = output_dir / "sample_radiance_field.mp4"
        imageio.mimsave(path, video, fps=30)
        written.append(str(path))
    if "mesh" in outputs:
        video = render_utils.render_video(outputs["mesh"][0])["normal"]
        path = output_dir / "sample_mesh.mp4"
        imageio.mimsave(path, video, fps=30)
        written.append(str(path))
    return written


def main() -> int:
    args = parse_args()
    mode = args.mode
    if mode == "auto":
        mode = "multi" if len(args.images) > 1 else "single"
    if mode == "single" and len(args.images) != 1:
        raise ValueError("Single-image mode expects exactly one input image.")
    if mode == "multi" and len(args.images) < 2:
        raise ValueError("Multi-image mode expects at least two input images.")
    if not torch.cuda.is_available():
        raise RuntimeError("TRELLIS inference requires a CUDA GPU.")

    output_dir = args.output_dir / datetime.now(timezone.utc).strftime("run-%Y%m%d-%H%M%S")
    output_dir.mkdir(parents=True, exist_ok=True)

    formats = normalized_formats(
        args.formats,
        export_glb=not args.no_glb,
        export_ply=not args.no_ply,
        render_videos=args.videos,
    )
    images = load_images(args.images)

    pipeline = TrellisImageTo3DPipeline.from_pretrained(args.model)
    pipeline.cuda()

    sampler_args = {
        "sparse_structure_sampler_params": {
            "steps": args.ss_steps,
            "cfg_strength": args.ss_cfg,
        },
        "slat_sampler_params": {
            "steps": args.slat_steps,
            "cfg_strength": args.slat_cfg,
        },
        "formats": formats,
        "preprocess_image": not args.skip_preprocess,
    }
    if mode == "multi":
        outputs = pipeline.run_multi_image(images, seed=args.seed, mode=args.multi_mode, **sampler_args)
    else:
        outputs = pipeline.run(images[0], seed=args.seed, **sampler_args)

    written = []
    if not args.no_glb:
        glb = postprocessing_utils.to_glb(
            outputs["gaussian"][0],
            outputs["mesh"][0],
            simplify=args.simplify,
            texture_size=args.texture_size,
        )
        path = output_dir / "sample.glb"
        glb.export(path)
        written.append(str(path))

    if not args.no_ply:
        path = output_dir / "sample.ply"
        outputs["gaussian"][0].save_ply(str(path))
        written.append(str(path))

    if args.videos:
        written.extend(render_videos(outputs, output_dir))

    metadata = {
        "model": args.model,
        "mode": mode,
        "multi_mode": args.multi_mode if mode == "multi" else None,
        "seed": args.seed,
        "inputs": [str(path) for path in args.images],
        "formats": formats,
        "sampler": {
            "sparse_structure_steps": args.ss_steps,
            "sparse_structure_cfg": args.ss_cfg,
            "slat_steps": args.slat_steps,
            "slat_cfg": args.slat_cfg,
        },
        "written": written,
    }
    metadata_path = output_dir / "metadata.json"
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(json.dumps({"output_dir": str(output_dir), "written": written}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
