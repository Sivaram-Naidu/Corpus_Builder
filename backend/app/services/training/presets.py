"""Base-model presets and memory tiers for the training kits.

Every id was checked on the Hugging Face Hub (Dec 2026): it exists and is not
gated. Memory figures are rough LoRA/QLoRA needs at the kit's default sequence
length; the kit warns when a choice looks too big for the stated memory.
"""

from __future__ import annotations

from app.schemas.training import ModelPreset

MLX_LM_VERSION = "0.32.2"  # config keys and CLI checked against this release's source

# mlx-community 4-bit models: MLX LM trains them with QLoRA automatically.
MLX_MODELS: list[ModelPreset] = [
    ModelPreset(id="mlx-community/Qwen3-1.7B-4bit", label="Qwen3 1.7B (4-bit)", family="qwen3",
                min_memory_gb=8, license="apache-2.0"),
    ModelPreset(id="mlx-community/Llama-3.2-1B-Instruct-4bit", label="Llama 3.2 1B Instruct (4-bit)", family="llama",
                min_memory_gb=8, license="llama3.2"),
    ModelPreset(id="mlx-community/Qwen3-4B-Instruct-2507-4bit", label="Qwen3 4B Instruct 2507 (4-bit)", family="qwen3",
                min_memory_gb=16, license="apache-2.0"),
    ModelPreset(id="mlx-community/Llama-3.2-3B-Instruct-4bit", label="Llama 3.2 3B Instruct (4-bit)", family="llama",
                min_memory_gb=16, license="llama3.2"),
    ModelPreset(id="mlx-community/Qwen3-8B-4bit", label="Qwen3 8B (4-bit)", family="qwen3",
                min_memory_gb=24, license="apache-2.0"),
    ModelPreset(id="mlx-community/Mistral-7B-Instruct-v0.3-4bit", label="Mistral 7B Instruct v0.3 (4-bit)",
                family="mistral", min_memory_gb=24, license="apache-2.0"),
    ModelPreset(id="mlx-community/Meta-Llama-3.1-8B-Instruct-4bit", label="Llama 3.1 8B Instruct (4-bit)",
                family="llama", min_memory_gb=24, license="llama3.1"),
    ModelPreset(id="mlx-community/Qwen3-14B-4bit", label="Qwen3 14B (4-bit)", family="qwen3",
                min_memory_gb=48, license="apache-2.0"),
]

# Unsloth's pre-quantized 4-bit checkpoints (QLoRA on NVIDIA). A free Colab/Kaggle T4 has 16 GB.
UNSLOTH_MODELS: list[ModelPreset] = [
    ModelPreset(id="unsloth/Llama-3.2-3B-Instruct-bnb-4bit", label="Llama 3.2 3B Instruct (4-bit)", family="llama",
                min_memory_gb=8, license="llama3.2", hf_model="unsloth/Llama-3.2-3B-Instruct"),
    ModelPreset(id="unsloth/Qwen3-4B-Instruct-2507-unsloth-bnb-4bit", label="Qwen3 4B Instruct 2507 (4-bit)",
                family="qwen3", min_memory_gb=8, license="apache-2.0", hf_model="Qwen/Qwen3-4B-Instruct-2507"),
    ModelPreset(id="unsloth/Qwen3-8B-unsloth-bnb-4bit", label="Qwen3 8B (4-bit)", family="qwen3",
                min_memory_gb=16, license="apache-2.0", hf_model="Qwen/Qwen3-8B"),
    ModelPreset(id="unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit", label="Llama 3.1 8B Instruct (4-bit)",
                family="llama", min_memory_gb=16, license="llama3.1", hf_model="unsloth/Meta-Llama-3.1-8B-Instruct"),
    ModelPreset(id="unsloth/mistral-7b-instruct-v0.3-bnb-4bit", label="Mistral 7B Instruct v0.3 (4-bit)",
                family="mistral", min_memory_gb=16, license="apache-2.0", hf_model="unsloth/mistral-7b-instruct-v0.3"),
    ModelPreset(id="unsloth/Qwen3-14B-unsloth-bnb-4bit", label="Qwen3 14B (4-bit)", family="qwen3",
                min_memory_gb=24, license="apache-2.0", hf_model="Qwen/Qwen3-14B"),
]

MEMORY_OPTIONS = [8, 16, 24, 32, 48, 64, 128]


def presets_for(trainer: str) -> list[ModelPreset]:
    return MLX_MODELS if trainer == "mlx" else UNSLOTH_MODELS


def default_model(trainer: str, memory_gb: int) -> ModelPreset:
    """The largest Qwen preset that fits (Apache-2.0, strong at small sizes), else the smallest preset."""
    models = presets_for(trainer)
    fitting = [m for m in models if m.min_memory_gb <= memory_gb and m.family == "qwen3"]
    return max(fitting, key=lambda m: m.min_memory_gb) if fitting else models[0]


def find_preset(trainer: str, model_id: str) -> ModelPreset | None:
    return next((m for m in presets_for(trainer) if m.id == model_id), None)


def guess_family(model_id: str) -> str:
    lowered = model_id.lower()
    for family in ("mixtral", "mistral", "llama", "qwen", "gemma", "phi"):
        if family in lowered:
            return {"qwen": "qwen3", "mixtral": "mistral"}.get(family, family)
    return "other"


def mlx_tier(memory_gb: int) -> dict[str, int | bool]:
    """MLX LM memory settings, following LORA.md's advice for low memory."""
    if memory_gb <= 8:
        return {"batch_size": 1, "grad_accum": 4, "num_layers": 4, "grad_checkpoint": True}
    if memory_gb <= 16:
        return {"batch_size": 2, "grad_accum": 2, "num_layers": 8, "grad_checkpoint": True}
    if memory_gb <= 32:
        return {"batch_size": 4, "grad_accum": 1, "num_layers": 16, "grad_checkpoint": False}
    return {"batch_size": 4, "grad_accum": 1, "num_layers": -1, "grad_checkpoint": False}
