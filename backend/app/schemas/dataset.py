"""Dataset building (Phase 3): format curated documents as training data,
validate it with Hugging Face Datasets, split it and export it for a trainer.

Like extraction and curation, the full configuration is stored on the job with
a hash, so a dataset can be rebuilt exactly."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

DatasetFormat = Literal["cpt_text", "sft_messages", "sft_prompt_completion", "sft_alpaca",
                        "dpo_standard", "dpo_conversational", "eval_qa"]
SFT_FORMATS = ("sft_messages", "sft_prompt_completion", "sft_alpaca")
DPO_FORMATS = ("dpo_standard", "dpo_conversational")
EVAL_FORMATS = ("eval_qa",)
ExportTarget = Literal["mlx", "hf", "openai"]

FORMAT_LABELS: dict[str, str] = {
    "cpt_text": "Continued pre-training (text)",
    "sft_messages": "Instruction tuning: chat messages",
    "sft_prompt_completion": "Instruction tuning: prompt / completion",
    "sft_alpaca": "Instruction tuning: Alpaca (instruction / input / output)",
    "dpo_standard": "Preference (DPO): prompt / chosen / rejected text",
    "dpo_conversational": "Preference (DPO): chat messages",
    "eval_qa": "Evaluation set: input / expected output",
}
TARGET_LABELS: dict[str, str] = {
    "mlx": "MLX LM (Apple Silicon Mac)",
    "hf": "Hugging Face / Unsloth / TRL (NVIDIA, local or cloud)",
    "openai": "Managed fine-tuning API (chat JSONL)",
}
# Which formats each trainer reads, per its documentation:
# - mlx-lm LORA.md: `text`, `messages` (chat), `prompt`/`completion`, tools. No Alpaca.
#   mlx-lm has no DPO trainer.
# - TRL dataset_formats (checked Dec 2026): preference rows are `prompt`/`chosen`/
#   `rejected`, as strings ("standard") or lists of {role, content} messages
#   ("conversational"); an explicit prompt is recommended. DPOTrainer and Unsloth read them.
# - Managed fine-tuning APIs (OpenAI-style): chat `messages` only. No preference
#   export: OpenAI's DPO format is no longer documented (its self-serve fine-tuning
#   shut down on 15 Dec 2026, per its docs) and other providers differ.
# - Evaluation sets are generic `id`/`input`/`expected_output` rows (Hugging Face layout).
TARGET_FORMATS: dict[str, tuple[str, ...]] = {
    "mlx": ("cpt_text", "sft_messages", "sft_prompt_completion"),
    "hf": ("cpt_text", "sft_messages", "sft_prompt_completion", "sft_alpaca",
           "dpo_standard", "dpo_conversational", "eval_qa"),
    "openai": ("sft_messages",),
}


class FieldMapping(BaseModel):
    """Which record fields hold the SFT prompt and response. None = auto-detect
    (instruction/question/prompt..., input/context, output/answer/response...).
    Records that already contain `messages` or ShareGPT `conversations` are used as-is."""

    model_config = ConfigDict(extra="forbid")

    instruction: str | None = Field(default=None, max_length=200)
    input: str | None = Field(default=None, max_length=200)
    output: str | None = Field(default=None, max_length=200)
    chosen: str | None = Field(default=None, max_length=200, description="Preference: the preferred response")
    rejected: str | None = Field(default=None, max_length=200, description="Preference: the worse response")

    @field_validator("instruction", "input", "output", "chosen", "rejected")
    @classmethod
    def _blank_is_auto(cls, value: str | None) -> str | None:
        return value.strip() or None if value is not None else None


class DatasetRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = Field(default="dataset", min_length=1, max_length=100)
    format: DatasetFormat = "cpt_text"
    target: ExportTarget = "hf"
    source: Literal["curated", "extracted"] = Field(
        default="curated",
        description="curated: documents kept by the latest curation run (cleaned). "
        "extracted: every extracted document, uncleaned (no curation needed).",
    )
    synthetic: Literal["none", "include", "only"] = Field(
        default="none",
        description="Approved synthetic pairs (Phase 4): leave out, add to the documents' rows, "
        "or build from them alone. Instruction-tuning formats only.",
    )
    chunk_chars: int = Field(
        default=6000, ge=500, le=200_000,
        description="CPT: split longer documents at paragraph boundaries (~4 characters per token).",
    )
    min_chars: int = Field(default=20, ge=1, le=100_000, description="Drop rows shorter than this.")
    system_prompt: str | None = Field(default=None, max_length=4000, description="Chat formats only.")
    fields: FieldMapping = Field(default_factory=FieldMapping)
    validation_fraction: float = Field(default=0.1, ge=0, le=0.5)
    test_fraction: float = Field(default=0.0, ge=0, le=0.5)
    seed: int = Field(default=42, ge=0, le=2**31 - 1)
    dedupe_rows: bool = Field(default=True, description="Drop rows that are exact copies of an earlier row.")
    exclude_held_out: bool = Field(
        default=True,
        description="Training builds: leave out documents and synthetic pairs used in this project's "
        "evaluation sets, so a model is never evaluated on what it trained on.",
    )

    @field_validator("name")
    @classmethod
    def _strip_name(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("Name must not be empty.")
        return value

    @field_validator("system_prompt")
    @classmethod
    def _blank_prompt(cls, value: str | None) -> str | None:
        return value.strip() or None if value is not None else None

    @model_validator(mode="after")
    def _compatible(self) -> DatasetRequest:
        if self.format not in TARGET_FORMATS[self.target]:
            allowed = ", ".join(FORMAT_LABELS[f] for f in TARGET_FORMATS[self.target])
            raise ValueError(
                f"{TARGET_LABELS[self.target]} does not read the '{FORMAT_LABELS[self.format]}' format. "
                f"Use one of: {allowed}."
            )
        if self.synthetic != "none" and self.format == "cpt_text":
            raise ValueError("Synthetic pairs are question/answer data: choose an instruction-tuning, preference "
                             "or evaluation format, or leave synthetic pairs out.")
        if self.format in EVAL_FORMATS:
            # An evaluation set is one held-out split.
            self.validation_fraction = 0.0
            self.test_fraction = 0.0
        if self.validation_fraction + self.test_fraction > 0.6:
            raise ValueError("Validation and test together may use at most 60% of the rows.")
        return self
