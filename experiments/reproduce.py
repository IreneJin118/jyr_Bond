"""Run and validate the Movies benchmark in a single command."""

import argparse
import json
from pathlib import Path
import subprocess
import sys

from .run_benchmark import CASES
from .validate_results import validate_results


ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "experiments" / "data" / "movies_4096.csv"

CHECK_ENV = """
import duckdb
import flash_attn
import torch
import transformers

if not torch.cuda.is_available():
    raise SystemExit("CUDA is unavailable in this Python environment")
print(f"CUDA device: {torch.cuda.get_device_name(0)}")
print(f"PyTorch {torch.__version__}, Transformers {transformers.__version__}, "
      f"FlashAttention {flash_attn.__version__}, DuckDB {duckdb.__version__}")
"""


def check_checkpoint(model: Path) -> None:
    if not model.is_dir():
        raise ValueError(f"Local model directory does not exist: {model}")
    for name in ("config.json", "generation_config.json"):
        if not (model / name).is_file():
            raise ValueError(f"Missing model file: {model / name}")
    index = model / "model.safetensors.index.json"
    if index.is_file():
        shards = set(json.loads(index.read_text(encoding="utf-8"))["weight_map"].values())
        missing = sorted(name for name in shards if not (model / name).is_file())
        if missing:
            raise ValueError(f"Missing checkpoint shards: {', '.join(missing)}")
    if not any(model.glob("*.safetensors")):
        raise ValueError(f"No local safetensors weights found in {model}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True, help="Local dense Qwen3 checkpoint")
    parser.add_argument("--model-name", help="Name recorded in the benchmark report")
    parser.add_argument("--output", type=Path, required=True, help="New directory for the run and validation")
    parser.add_argument("--smoke", action="store_true", help="Verify the workflow with smaller batches and one repeat")
    args = parser.parse_args()
    output = args.output.expanduser().resolve()
    model = args.model.expanduser().resolve()
    if output.exists():
        parser.error(f"output directory already exists: {output}")
    if not DATA.is_file():
        parser.error(f"packaged Movies CSV not found: {DATA}")
    try:
        check_checkpoint(model)
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))

    sizes, repeats, partition_size, warmup_rows = (64, 128), 1, 32, 16
    if not args.smoke:
        sizes, repeats, partition_size, warmup_rows = (1024, 4096), 3, 256, 64

    # Run CUDA preflight in a child so its context is released before measuring.
    print("[1/3] Checking experiment environment", flush=True)
    try:
        subprocess.run([sys.executable, "-c", CHECK_ENV], cwd=ROOT, check=True)
    except subprocess.CalledProcessError:
        parser.exit(1, "Environment check failed. Verify the CUDA Python environment and FlashAttention installation.\n")

    command = [
        sys.executable, "-u", "-m", "experiments.run_benchmark",
        "--model", str(model), "--data", str(DATA), "--output", str(output),
        "--sizes", *(str(size) for size in sizes), "--repeats", str(repeats),
        "--partition-size", str(partition_size), "--warmup-rows", str(warmup_rows),
    ]
    if args.model_name is not None:
        command += ["--model-name", args.model_name]
    print(f"[2/3] Measuring {len(sizes) * repeats * len(CASES)} runs", flush=True)
    try:
        subprocess.run(command, cwd=ROOT, check=True)
    except subprocess.CalledProcessError as error:
        parser.exit(error.returncode or 1, f"Benchmark failed. See the error above and any results in {output}.\n")

    print("[3/3] Validating results", flush=True)
    try:
        validation = validate_results(output, DATA, sizes, repeats)
        validation["mode"] = "smoke" if args.smoke else "formal"
        validation_path = output / "validation.json"
        validation_path.write_text(json.dumps(validation, indent=2) + "\n", encoding="utf-8")
    except (OSError, ValueError) as error:
        parser.exit(1, f"Validation failed: {error}\n")
    print(f"Reproduction complete: {output}")
    print(f"Validation report: {validation_path}")


if __name__ == "__main__":
    main()
