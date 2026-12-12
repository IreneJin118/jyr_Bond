"""Prepare a fresh Linux GPU environment and reproduce the Movies experiment."""

import argparse
import os
from pathlib import Path
import platform
import subprocess
import sys
import tempfile
import venv

from .reproduce import CHECK_ENV, ROOT, check_checkpoint


MODEL_NAME = "Qwen3-4B"
MODEL_REVISION = "1cfa9a7208912126459214e8b04321603b3df60c"
WORK_DIR = ROOT.with_name(f"{ROOT.name}_reproduction")
PYPI_INDEX = "https://pypi.tuna.tsinghua.edu.cn/simple"
TORCH_INDEX = "https://download.pytorch.org/whl/cu128"
TORCH_REQUIREMENT = "torch==2.7.1+cu128"
HF_MIRROR = "https://hf-mirror.com"
FLASH_REQUIREMENT = "flash-attn==2.8.0.post2"
FLASH_WHEEL = (
    "https://github.com/Dao-AILab/flash-attention/releases/download/v2.8.0.post2/"
    "flash_attn-2.8.0.post2%2Bcu12torch2.7cxx11abiTRUE-cp312-cp312-linux_x86_64.whl"
    "#sha256=fc596b041e6d43cd00886a4715234accd75a8e93813c8ed0ad17b47466693610"
)
CHECK_REQUIREMENTS = """
from importlib.metadata import PackageNotFoundError, version
import sys

try:
    from packaging.requirements import Requirement

    for requirement in map(Requirement, sys.argv[1:]):
        if version(requirement.name) not in requirement.specifier:
            sys.exit(1)
except (ImportError, PackageNotFoundError):
    sys.exit(1)
"""
DOWNLOAD_MODEL = """
import os
import sys

# Use HTTP for Hub mirrors that do not proxy Xet's token endpoint.
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
from huggingface_hub import snapshot_download

snapshot_download(
    repo_id=sys.argv[1], revision=sys.argv[2], local_dir=sys.argv[3],
    endpoint=sys.argv[4], token=False,
    allow_patterns=[
        "LICENSE", "config.json", "generation_config.json", "tokenizer.json",
        "tokenizer_config.json", "model.safetensors.index.json", "model-*.safetensors",
    ],
)
"""


def run_python(python: Path, *args: str, check: bool = True):
    return subprocess.run(
        [str(python), "-B", *args], cwd=ROOT, check=check,
        env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
    )


def prepare_python(work_dir: Path, pypi_index: str) -> Path:
    import tomllib

    venv_dir = work_dir / "venv"
    python = venv_dir / "bin" / "python"
    if not (venv_dir / "bin" / "pip").is_file():
        venv.EnvBuilder(with_pip=True).create(venv_dir)

    with (ROOT / "pyproject.toml").open("rb") as config:
        extras = tomllib.load(config)["project"]["optional-dependencies"]
    requirements = [TORCH_REQUIREMENT, *extras["cuda"], *extras["database"]]
    installed = run_python(
        python, "-c", CHECK_REQUIREMENTS, *requirements, FLASH_REQUIREMENT,
        check=False,
    )
    if installed.returncode:
        pip_install = ("-m", "pip", "install", "--disable-pip-version-check", "--only-binary=:all:")
        run_python(python, *pip_install, "--index-url", TORCH_INDEX, "--no-deps", TORCH_REQUIREMENT)
        run_python(python, *pip_install, "--index-url", pypi_index, *requirements, FLASH_WHEEL)
    return python


def verify_model(model: Path) -> None:
    check_checkpoint(model)
    for filename in ("tokenizer.json", "tokenizer_config.json"):
        if not (model / filename).is_file():
            raise ValueError(f"Missing tokenizer file: {model / filename}")


def prepare_model(python: Path, work_dir: Path, endpoint: str) -> Path:
    model = work_dir / "models" / f"{MODEL_NAME}-{MODEL_REVISION}"
    try:
        verify_model(model)
    except (OSError, ValueError, KeyError):
        print(f"Downloading Qwen/{MODEL_NAME} from {endpoint} to {model}", flush=True)
        run_python(python, "-c", DOWNLOAD_MODEL, f"Qwen/{MODEL_NAME}", MODEL_REVISION, str(model), endpoint)
        verify_model(model)
    return model


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-dir", type=Path, default=WORK_DIR, help="Directory for the venv, model and runs")
    parser.add_argument("--model", type=Path, help="Reuse this existing local Qwen3-4B checkpoint")
    parser.add_argument("--output", type=Path, help="New output directory. Defaults to a new run under --work-dir")
    parser.add_argument("--pypi-index", default=PYPI_INDEX, help=f"Index for Python dependencies (default: {PYPI_INDEX})")
    parser.add_argument("--hf-endpoint", default=os.getenv("HF_ENDPOINT") or HF_MIRROR,
                        help=f"Checkpoint endpoint (default: HF_ENDPOINT or {HF_MIRROR})")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--smoke", action="store_true", help="Run the short experiment and validate it")
    mode.add_argument("--prepare-only", action="store_true", help="Prepare and check the environment and model")
    args = parser.parse_args()
    if (sys.platform != "linux" or platform.machine() != "x86_64"
            or platform.python_implementation() != "CPython" or sys.version_info[:2] != (3, 12)):
        parser.error("Automatic setup requires Linux x86_64 and CPython 3.12")

    import fcntl

    work_dir = args.work_dir.expanduser().resolve()
    output = args.output.expanduser().resolve() if args.output else None
    model = args.model.expanduser().resolve() if args.model else None
    if output is not None and output.exists():
        parser.error(f"Output directory already exists: {output}")
    try:
        if model is not None:
            verify_model(model)
        work_dir.mkdir(parents=True, exist_ok=True)
        with (work_dir / ".setup.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            print(f"Preparing Python environment in {work_dir}", flush=True)
            python = prepare_python(work_dir, args.pypi_index)
            run_python(python, "-c", CHECK_ENV)
            if model is None:
                model = prepare_model(python, work_dir, args.hf_endpoint)
        print(f"Environment and model ready: {model}", flush=True)
        if args.prepare_only:
            return
        if output is None:
            output = Path(tempfile.mkdtemp(prefix="run-", dir=work_dir)) / "results"
        command = ["-m", "experiments.reproduce", "--model", str(model), "--model-name", MODEL_NAME,
                   "--output", str(output)]
        if args.smoke:
            command.append("--smoke")
        run_python(python, *command)
    except subprocess.CalledProcessError as error:
        parser.exit(1, f"Reproduction command failed (exit {error.returncode}). See the preceding output.\n")
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"Could not prepare reproduction: {error}\n")


if __name__ == "__main__":
    main()
