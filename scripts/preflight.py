import importlib
import json
import os
import sys

import torch


MODULES = [
    "PIL",
    "imageio",
    "rembg",
    "transformers",
    "utils3d",
    "xformers",
    "spconv.pytorch",
    "nvdiffrast.torch",
    "diffoctreerast",
    "diff_gaussian_rasterization",
    "kaolin",
    "gradio",
]


def main() -> int:
    require_cuda = os.environ.get("TRELLIS_PREFLIGHT_REQUIRE_CUDA", "1") not in {"0", "false", "False"}
    if os.environ.get("ATTN_BACKEND", "xformers") == "flash_attn":
        MODULES.append("flash_attn")

    result = {
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(),
        "device_count": torch.cuda.device_count(),
        "devices": [],
        "modules": {},
    }
    for index in range(torch.cuda.device_count()):
        props = torch.cuda.get_device_properties(index)
        result["devices"].append(
            {
                "index": index,
                "name": props.name,
                "total_memory_gb": round(props.total_memory / 1024**3, 2),
                "capability": f"{props.major}.{props.minor}",
            }
        )

    for module in MODULES:
        try:
            imported = importlib.import_module(module)
            result["modules"][module] = vars(imported).get("__version__", "ok")
        except Exception as exc:
            result["modules"][module] = f"missing: {exc}"

    print(json.dumps(result, indent=2, sort_keys=True))
    missing = [name for name, value in result["modules"].items() if str(value).startswith("missing:")]
    if missing or (require_cuda and not result["cuda_available"]):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
