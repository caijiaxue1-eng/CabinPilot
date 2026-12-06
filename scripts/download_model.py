"""Download the BGE snapshot used by CabinPilot's calibrated fusion."""

import hashlib
from pathlib import Path


MODEL_ID = "BAAI/bge-small-zh-v1.5"
REVISION = "7999e1d3359715c523056ef9478215996d62a620"
WEIGHTS_SHA256 = "354763b9b1357bc9c44f62c6be2276321081ed2567773608c0d0785b61d5a026"
MODEL_DIR = Path(__file__).resolve().parents[1] / "models" / MODEL_ID.split("/")[1]


def main():
    try:
        from huggingface_hub import snapshot_download
    except ImportError:
        raise SystemExit("Install the model dependencies: python -m pip install -r requirements-embeddings.txt") from None

    snapshot_download(
        repo_id=MODEL_ID,
        revision=REVISION,
        local_dir=MODEL_DIR,
        allow_patterns=["*.json", "vocab.txt", "model.safetensors", "LICENSE", "README.md"],
    )
    with (MODEL_DIR / "model.safetensors").open("rb") as weights:
        if hashlib.file_digest(weights, "sha256").hexdigest() != WEIGHTS_SHA256:
            raise SystemExit("BGE checksum mismatch. Remove the local model directory before downloading again.")
    print(f"BGE ready at {MODEL_DIR}")


if __name__ == "__main__":
    main()
