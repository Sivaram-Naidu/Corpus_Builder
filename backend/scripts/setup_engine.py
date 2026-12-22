"""Create or update an isolated framework environment.

Usage (from backend/):
    python scripts/setup_engine.py docling --prefetch-models
    python scripts/setup_engine.py dpk --prefetch-models
    python scripts/setup_engine.py --list

Each engine gets its own virtualenv under backend/engines/<name>/.venv so that
frameworks with heavy or conflicting dependencies (PyTorch, pinned NumPy, ...)
never touch the API server's environment. Uses `uv` when available (much
faster), otherwise `python -m venv` + pip. `--prefetch-models` downloads the
models an engine needs so later jobs run offline.
"""

from __future__ import annotations

import argparse
import hashlib
import shutil
import subprocess
import sys
import urllib.request
from pathlib import Path

ENGINES_DIR = Path(__file__).resolve().parents[1] / "engines"
ENGINE_PYTHON = "3.12"

# fastText language-ID model used by DPK lang_id (176 languages, 0.9 MB).
# DPK's default is the 1.2 GB Hugging Face model; this official compressed
# model gives the same label set and loads through DPK's local-path loader.
LID_URL = "https://dl.fbaipublicfiles.com/fasttext/supervised-models/lid.176.ftz"
LID_SHA256 = "8f3472cfe8738a7b6099e8e999c3cbfae0dcd15696aac7d7738a8039db603e83"


def run(cmd: list[str]) -> None:
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def env_python(venv: Path) -> Path:
    return venv / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")


def prefetch_docling(py: Path) -> None:
    tool = py.parent / ("docling-tools.exe" if sys.platform == "win32" else "docling-tools")
    # Layout + table models and the RapidOCR models (~hundreds of MB, Hugging Face).
    run([str(tool), "models", "download", "layout", "tableformer", "rapidocr"])


def prefetch_dpk(py: Path) -> None:
    models = ENGINES_DIR / "dpk" / "models"
    models.mkdir(parents=True, exist_ok=True)
    target = models / "lid.176.ftz"
    if not target.is_file() or hashlib.sha256(target.read_bytes()).hexdigest() != LID_SHA256:
        print(f"Downloading {LID_URL}", flush=True)
        tmp = target.with_suffix(".part")
        urllib.request.urlretrieve(LID_URL, tmp)
        digest = hashlib.sha256(tmp.read_bytes()).hexdigest()
        if digest != LID_SHA256:
            tmp.unlink(missing_ok=True)
            sys.exit(f"Checksum mismatch for lid.176.ftz ({digest}); not installed.")
        tmp.replace(target)
    print(f"Language-ID model: {target}")
    # NLTK tokenizer used by the Gopher repetition annotator.
    nltk_dir = ENGINES_DIR / "dpk" / "nltk_data"
    run([str(py), "-I", "-c",
         f"import nltk; assert nltk.download('punkt_tab', download_dir={str(nltk_dir)!r}, quiet=True)"])
    print(f"NLTK data: {nltk_dir}")


ENGINES = {
    "docling": {
        "description": "Docling document conversion for PDF/DOCX (Phase 1)",
        "prefetch": prefetch_docling,
    },
    "dpk": {
        "description": "IBM Data Prep Kit dedup, quality, language ID and filtering (Phase 2)",
        "prefetch": prefetch_dpk,
    },
    "sdk": {
        "description": "Meta Synthetic Data Kit QA generation and LLM-judge curation (Phase 4)",
        "prefetch": None,
    },
}


def setup(name: str, prefetch: bool) -> None:
    engine_dir = ENGINES_DIR / name
    requirements = engine_dir / "requirements.txt"
    if name not in ENGINES or not requirements.is_file():
        sys.exit(f"Unknown engine '{name}'. Known: {', '.join(ENGINES)}")
    venv = engine_dir / ".venv"
    uv = shutil.which("uv")

    if not env_python(venv).exists():
        if uv:  # uv downloads Python 3.12 itself if this machine does not have it
            run([uv, "venv", str(venv), "--python", ENGINE_PYTHON])
        elif f"{sys.version_info.major}.{sys.version_info.minor}" != ENGINE_PYTHON:
            sys.exit(
                f"The engines are pinned to and tested on Python {ENGINE_PYTHON}, but this is Python "
                f"{sys.version_info.major}.{sys.version_info.minor} and uv is not installed. "
                "Install uv (macOS: `brew install uv`; any OS: https://docs.astral.sh/uv/) and rerun, "
                f"or run this script with Python {ENGINE_PYTHON}."
            )
        else:
            run([sys.executable, "-m", "venv", str(venv)])
    py = env_python(venv)
    if uv:
        run([uv, "pip", "install", "--python", str(py), "-r", str(requirements)])
    else:
        run([str(py), "-m", "pip", "install", "--upgrade", "pip"])
        run([str(py), "-m", "pip", "install", "-r", str(requirements)])

    if prefetch and ENGINES[name]["prefetch"]:
        ENGINES[name]["prefetch"](py)  # type: ignore[operator]
    print(f"\nEngine '{name}' ready: {py}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("engine", nargs="?", help="engine name")
    parser.add_argument("--prefetch-models", action="store_true", help="download models now (offline use later)")
    parser.add_argument("--list", action="store_true", help="list engines")
    args = parser.parse_args()
    if args.list or not args.engine:
        for name, info in ENGINES.items():
            installed = env_python(ENGINES_DIR / name / ".venv").exists()
            print(f"{name:12} {'installed' if installed else 'not installed':14} {info['description']}")
        return
    setup(args.engine, args.prefetch_models)


if __name__ == "__main__":
    main()
