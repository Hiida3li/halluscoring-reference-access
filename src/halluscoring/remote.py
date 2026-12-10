"""The Modal app: one GPU function that fine-tunes one encoder per call.

All Modal names start with "halluscoring", so nothing mixes with other projects
in the same workspace. The data arrives as the function's argument and the
scores go back as its return value: only the downloaded encoders are stored on
Modal, in the volume.
"""

from __future__ import annotations

import json
from pathlib import Path

import modal

APP_NAME = "halluscoring"
VOLUME_NAME = "halluscoring-cache"
GPU = "L4"
REQUIREMENTS = Path(__file__).resolve().parents[2] / "requirements" / "gpu.txt"

app = modal.App(APP_NAME)
volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)
image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install(requirements=[str(REQUIREMENTS)])
    .env({"HF_HOME": "/cache/huggingface", "TOKENIZERS_PARALLELISM": "false"})
    .add_local_python_source("halluscoring")
)


@app.function(
    image=image,
    gpu=GPU,
    volumes={"/cache": volume},
    secrets=[modal.Secret.from_name("huggingface")],
    timeout=60 * 60,
)
def fine_tune(job: dict) -> dict:
    from halluscoring.training import run_job

    result = run_job(job)
    volume.commit()
    # Send back plain JSON values only: the Mac has no torch, so it cannot read torch objects
    # such as torch.__version__.
    return json.loads(json.dumps(result))
