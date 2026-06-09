# Local Docker Setup

This repo is configured to run TRELLIS in Docker on Linux-compatible NVIDIA GPU hosts, including local Docker Desktop with NVIDIA runtime, AWS GPU instances, and DigitalOcean GPU Droplets.

## Requirements

- Docker with Compose.
- NVIDIA GPU with at least 16 GB VRAM.
- NVIDIA Container Toolkit / NVIDIA Docker runtime available to Docker.
- Internet access for first-run model downloads from Hugging Face and Torch Hub.

The image is built for CUDA 11.8 and GPU architectures `8.0;8.6;8.9`, covering common A100, A10, L4/L40, and Ada workstation GPUs.

## Build And Verify

```sh
docker compose build demo
docker compose run --rm dev python scripts/preflight.py
```

The preflight command should show `cuda_available: true` and every module as `ok`.

## Web Demo With Auto-Restart

```sh
docker compose up demo
```

Open `http://localhost:7860`. The demo service uses `watchfiles`, so edits to `app.py`, `trellis/`, or `configs/` restart the Gradio process automatically.

## Inputs Folder UI

Double-click `launch-folder-ui.bat`, or run:

```sh
docker compose up folder-ui
```

Open `http://localhost:7861`. This UI reads image files from `inputs/`, lets you select one or more files, and writes generated assets to `outputs/run-*`.

To stop the folder UI, double-click `stop-folder-ui.bat`, or run:

```sh
docker compose stop folder-ui
```

To inspect logs:

```sh
docker compose logs -f folder-ui
```

## CLI Testing With Local Images

Put images in `inputs/`; generated assets are written to `outputs/`.

Single image:

```sh
docker compose run --rm dev python scripts/run_image_to_3d.py inputs/my-object.png --ss-steps 12 --slat-steps 12
```

Multiple views:

```sh
docker compose run --rm dev python scripts/run_image_to_3d.py inputs/front.png inputs/side.png inputs/back.png --mode multi --multi-mode stochastic --ss-steps 12 --slat-steps 12
```

For a first low-memory test on a 16 GB GPU, reduce steps and skip video rendering:

```sh
docker compose run --rm dev python scripts/run_image_to_3d.py inputs/my-object.png --ss-steps 4 --slat-steps 4 --no-glb --no-ply --formats mesh
```

Useful outputs:

- `sample.glb`: textured mesh for DCC/game engines.
- `sample.ply`: 3D Gaussian point cloud.
- `sample_*.mp4`: optional turntable videos when `--videos` is passed.
- `metadata.json`: model, seed, sampler settings, inputs, and generated paths.

## Cloud Notes

On AWS or DigitalOcean, open port `7860` only to trusted IPs if using the Gradio demo. Keep the Hugging Face, Torch, and pip cache volumes between runs to avoid repeated multi-GB downloads.
