"""Configuration management for the MAGIC-VQA pipeline."""

from dataclasses import dataclass, field
from pathlib import Path

import yaml


@dataclass
class EncoderConfig:
    """CLIP and BLIP-2 encoder settings."""
    clip_model_id: str = "openai/clip-vit-large-patch14"
    blip2_model_id: str = "Salesforce/blip2-opt-2.7b"
    device: str = "cuda"
    embedding_dim: int = 768
    use_fp16: bool = True


@dataclass
class RetrievalConfig:
    """Cognitive-aware retrieval settings (FAISS + ATOMIC2020)."""
    index_path: str = "data/atomic_clip.index"
    metadata_path: str = "data/id2text.csv"
    k_retrieve_per_stage: int = 500
    k_final_per_stage: int = 3
    tau: float = 0.05
    chain_boost: float = 0.5
    alpha: float = 0.6


@dataclass
class VLMConfig:
    """Answer VLM settings."""
    model_id: str = "Qwen/Qwen2-VL-7B-Instruct"
    max_new_tokens: int = 256
    temperature: float = 0.3
    device: str = "cuda:0"
    torch_dtype: str = "float16"
    hf_token: str = ""


@dataclass
class Config:
    """Main configuration container."""
    encoder: EncoderConfig = field(default_factory=EncoderConfig)
    retrieval: RetrievalConfig = field(default_factory=RetrievalConfig)
    vlm: VLMConfig = field(default_factory=VLMConfig)


def _section_map(config: Config) -> dict:
    return {
        "encoder": config.encoder,
        "retrieval": config.retrieval,
        "vlm": config.vlm,
    }


def load_config(path: str) -> Config:
    """Load configuration from a YAML file, falling back to defaults."""
    config = Config()

    if not Path(path).exists():
        print(f"Config file not found at {path}, using defaults.")
        return config

    with open(path, "r") as f:
        data = yaml.safe_load(f)

    if data is None:
        return config

    for section_name, section_obj in _section_map(config).items():
        if section_name in data:
            for key, value in data[section_name].items():
                if hasattr(section_obj, key):
                    setattr(section_obj, key, value)

    return config


def apply_overrides(config: Config, overrides: list[str]) -> Config:
    """Apply CLI overrides in the form 'section.key=value' to a Config."""
    section_map = _section_map(config)

    for item in overrides:
        if "=" not in item:
            raise ValueError(f"Invalid override '{item}', expected section.key=value")

        key_path, value = item.split("=", 1)
        parts = key_path.split(".")
        if len(parts) != 2:
            raise ValueError(
                f"Invalid override key '{key_path}', expected section.key"
            )

        section_name, field_name = parts
        section_obj = section_map.get(section_name)
        if section_obj is None:
            raise ValueError(
                f"Unknown config section '{section_name}'. "
                f"Available: {list(section_map)}"
            )
        if not hasattr(section_obj, field_name):
            raise ValueError(
                f"Unknown field '{field_name}' in section '{section_name}'"
            )

        current = getattr(section_obj, field_name)
        if isinstance(current, bool):
            cast_value = value.lower() in ("true", "1", "yes")
        elif isinstance(current, int):
            cast_value = int(value)
        elif isinstance(current, float):
            cast_value = float(value)
        else:
            cast_value = value

        setattr(section_obj, field_name, cast_value)
        print(f"  Override: {section_name}.{field_name} = {cast_value!r}")

    return config
