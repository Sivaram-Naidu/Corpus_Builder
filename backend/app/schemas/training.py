"""Training hand-off (Phase 7): a downloadable kit with the dataset, a trainer
config, scripts and instructions, for MLX LM on an Apple Silicon Mac or
Unsloth / TRL on an NVIDIA GPU (local, Colab, Kaggle or rented).

CorpusForge does not train models itself: training needs a GPU this machine
may not have. The kit is generated from the dataset's real statistics."""

from __future__ import annotations

import re
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

Trainer = Literal["mlx", "unsloth"]

# Model ids end up in shell scripts and YAML, so only plain Hugging Face ids are accepted.
MODEL_ID_PATTERN = r"^[A-Za-z0-9][A-Za-z0-9_.\-]{0,95}/[A-Za-z0-9][A-Za-z0-9_.\-]{0,95}$"


class ModelPreset(BaseModel):
    id: str
    label: str
    family: str  # llama / mistral / qwen3 / gemma: decides how GGUF export works
    min_memory_gb: int  # Mac unified memory (MLX) or GPU memory (Unsloth) it needs for LoRA
    license: str
    hf_model: str | None = None  # full-precision id for the plain-TRL route (Unsloth 4-bit only loads on NVIDIA)


class TrainingKitRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    trainer: Trainer | None = Field(default=None, description="Default: from the dataset's target (mlx or hf).")
    base_model: str | None = Field(default=None, max_length=192,
                                   description="Hugging Face model id. Default: the best preset that fits memory_gb.")
    memory_gb: int = Field(default=16, ge=8, le=512,
                           description="Mac unified memory (MLX) or GPU memory (Unsloth), in GB.")
    epochs: float | None = Field(default=None, gt=0, le=20)
    learning_rate: float | None = Field(default=None, gt=0, le=0.01)
    lora_rank: int | None = Field(default=None, ge=1, le=256)
    max_seq_length: int | None = Field(default=None, ge=128, le=32768)
    eval_dataset_id: str | None = Field(default=None, max_length=32,
                                        description="An evaluation set of this project to bundle with evaluate.py.")
    export_gguf: bool = Field(default=True, description="Include export steps to GGUF / Ollama.")
    model_name: str = Field(default="my-model", description="Name for the Ollama model.")

    @field_validator("base_model")
    @classmethod
    def _model_id(cls, value: str | None) -> str | None:
        value = value.strip() if value else None
        if value and not re.fullmatch(MODEL_ID_PATTERN, value):
            raise ValueError("Enter a Hugging Face model id like org/model-name (letters, digits, '.', '_', '-').")
        return value or None

    @field_validator("model_name")
    @classmethod
    def _ollama_name(cls, value: str) -> str:
        if not re.fullmatch(r"[a-z0-9][a-z0-9._-]{0,63}", value):
            raise ValueError("Use lowercase letters, digits, '.', '_' or '-' for the Ollama model name.")
        return value


class TrainingPlan(BaseModel):
    """What the kit will contain: resolved settings, commands and warnings."""

    trainer: Trainer
    trainer_label: str
    kind: Literal["cpt", "sft", "dpo"]
    base_model: str
    model_family: str
    settings: dict[str, float | int | str | bool | None]
    commands: list[str]
    files: list[str]
    warnings: list[str]
    config_preview: str  # lora_config.yaml (MLX) or kit_config.json (Unsloth)


class TrainingPresets(BaseModel):
    mlx: list[ModelPreset]
    unsloth: list[ModelPreset]
    memory_options: list[int]
