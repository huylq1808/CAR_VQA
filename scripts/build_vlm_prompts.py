"""
Build VLM prompts directly from multistage cognitive retrieval.

Takes the commonsense facts retrieved by the Cognitive-Aware Retriever and
formats them into a structured VLM prompt organized by cognitive layers
(Observation, Dynamics, Inference).

Usage (single .pt):
    python scripts/build_vlm_prompts.py \
        --config configs/default.yaml \
        --data data/processed_dataset.pt \
        --split test \
        --output outputs/vlm_prompts.pt

Sharded (low-RAM / Colab):
    python scripts/build_vlm_prompts.py \
        --config configs/default.yaml \
        --data data/textvqa_processed_val_shard00_of_05.pt \
             data/textvqa_processed_val_shard01_of_05.pt \
             data/textvqa_processed_val_shard02_of_05.pt \
             data/textvqa_processed_val_shard03_of_05.pt \
             data/textvqa_processed_val_shard04_of_05.pt \
        --split validation \
        --dataset-name textvqa \
        --output outputs/textvqa_vlm_prompts.pt \
        --output-shards 5

On-the-fly from HuggingFace:
    python scripts/build_vlm_prompts.py \
        --config configs/default.yaml \
        --dataset derek-thomas/ScienceQA \
        --dataset-name scienceqa \
        --split test \
        --output outputs/vlm_prompts.pt
"""

import argparse
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch

sys.path.insert(0, str(Path(__file__).parent.parent))

from config import load_config, apply_overrides

OPTION_LABELS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"

SPLIT_MAP = {"train": "train", "validation": "val", "test": "test", "dev": "dev"}

MMMU_SUBJECTS = [
    "Accounting", "Agriculture", "Architecture_and_Engineering", "Art",
    "Art_Theory", "Basic_Medical_Science", "Biology", "Chemistry",
    "Clinical_Medicine", "Computer_Science", "Design",
    "Diagnostics_and_Laboratory_Medicine", "Economics", "Electronics",
    "Energy_and_Power", "Finance", "Geography", "History", "Literature",
    "Manage", "Marketing", "Materials", "Math", "Mechanical_Engineering",
    "Music", "Pharmacy", "Physics", "Psychology", "Public_Health", "Sociology",
]

STAGE_LABELS = {0: "Observation", 1: "Dynamics", 2: "Inference"}


# ------------------------------------------------------------------
# Fact formatting
# ------------------------------------------------------------------

def _format_structured_facts(
    structured_q: Dict,
    structured_i: Dict,
    structured_c: Dict,
) -> str:
    """Merge structured dicts from image/question/caption into a layered block."""
    merged: Dict[int, List[str]] = {}
    for src in (structured_i, structured_q, structured_c):
        for stage_rank, texts in src.items():
            rank = int(stage_rank)
            merged.setdefault(rank, []).extend(texts)

    for rank in merged:
        merged[rank] = list(dict.fromkeys(merged[rank]))

    lines = []
    for rank in sorted(merged.keys()):
        label = STAGE_LABELS.get(rank, f"Stage {rank}")
        facts = merged[rank]
        if not facts:
            continue
        lines.append(f"{label}:")
        lines.extend(f"- {fact}" for fact in facts)
        lines.append("")
    return "\n".join(lines).strip()


def _format_flat_facts(
    facts_q: List[str],
    facts_i: List[str],
    facts_c: List[str],
) -> str:
    """Fallback: merge flat fact lists into a bullet-list block."""
    all_facts = list(dict.fromkeys(facts_i + facts_q + facts_c))
    if not all_facts:
        return ""
    return "\n".join(f"- {f}" for f in all_facts)


def format_commonsense_block(sample: Dict[str, Any]) -> str:
    """Build the commonsense knowledge block from a preprocessed sample.

    Prefers the structured (cognitive-layered) format; falls back to a flat
    relevance-tagged list.
    """
    structured_q = sample.get("cs_q_structured") or {}
    structured_i = sample.get("cs_i_structured") or {}
    structured_c = sample.get("cs_c_structured") or {}

    if any(d for d in (structured_q, structured_i, structured_c) if d):
        block = _format_structured_facts(structured_q, structured_i, structured_c)
        if block:
            return (
                "Retrieved Commonsense Knowledge\n\n"
                "Observation facts describe visible objects, attributes, or states.\n"
                "Dynamics facts describe actions, interactions, or causal relationships.\n"
                "Inference facts describe likely conclusions or implications.\n\n"
                f"{block}"
            )

    facts_q = sample.get("cs_q_text") or []
    facts_i = sample.get("cs_i_text") or []
    facts_c = sample.get("cs_c_text") or []
    block = _format_flat_facts(facts_q, facts_i, facts_c)
    if block:
        return f"Retrieved Commonsense Knowledge:\n{block}"

    return ""


# ------------------------------------------------------------------
# VLM prompt builder
# ------------------------------------------------------------------

def build_vlm_prompt(
    question: str,
    choices: List[str],
    caption: str = "",
    commonsense_block: str = "",
    hint: str = "",
    ocr_tokens: Optional[List[str]] = None,
) -> str:
    """Build a structured VLM prompt from retrieved commonsense knowledge.

    The layout mirrors the template documented in the report appendix:
    intro, caption, hint, commonsense (by cognitive layer), question,
    answer choices, and instructions.
    """
    parts = []

    if choices:
        parts.append(
            "You are given an image, a science question, answer choices, "
            "and retrieved commonsense knowledge."
        )
    else:
        parts.append(
            "You are given an image, a question, and retrieved commonsense "
            "knowledge."
        )

    if caption:
        parts.append(f"Image Caption (may be incomplete or noisy):\n{caption}")

    if hint:
        parts.append(f"Hint (lecture context):\n{hint}")

    if commonsense_block:
        parts.append(commonsense_block)

    parts.append(f"Question:\n{question}")

    if ocr_tokens:
        parts.append(f"Reference OCR tokens:\n{', '.join(ocr_tokens)}")

    if choices:
        options_text = "\n".join(
            f"{OPTION_LABELS[i]}. {choice}" for i, choice in enumerate(choices)
        )
        parts.append(f"Answer Choices:\n{options_text}")

    if choices:
        parts.append(
            "Instructions:\n"
            "- Use the image as the primary source of evidence.\n"
            "- Use the hint (lecture context) as important background knowledge "
            "for the question.\n"
            "- Verify Observation facts against the image.\n"
            "- Use Dynamics facts to understand relationships and processes.\n"
            "- Use Inference facts only when supported by the image and question.\n"
            "- Ignore irrelevant or conflicting retrieved knowledge.\n"
            "- Compare all answer choices before selecting the best answer.\n"
            "- Select exactly one option.\n\n"
            "Respond with ONLY:\n"
            "Answer: X"
        )
    else:
        parts.append(
            "Instructions:\n"
            "- Use the image as the primary source of evidence.\n"
            "- Verify Observation facts against the image.\n"
            "- Use Dynamics facts to understand relationships and processes.\n"
            "- Use Inference facts only when supported by the image and question.\n"
            "- Ignore irrelevant or conflicting retrieved knowledge.\n"
            "- Answer with a short text (a word, number, or short phrase).\n\n"
            "Respond with ONLY:\n"
            "Answer: <your answer>"
        )

    return "\n\n".join(parts)


# ------------------------------------------------------------------
# Prompt-data list builder
# ------------------------------------------------------------------

def _build_prompt_data_list(samples: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Build a list of VLM prompt dicts from preprocessed samples."""
    prompt_data = []
    for sample in samples:
        images = sample.get("images")
        hint = sample.get("hint") or sample.get("_hint", "")

        commonsense_block = format_commonsense_block(sample)

        prompt_text = build_vlm_prompt(
            question=sample["question_text"],
            choices=sample["choices_text"],
            caption=sample.get("caption_text", ""),
            commonsense_block=commonsense_block,
            hint=hint,
            ocr_tokens=sample.get("ocr_tokens"),
        )

        entry = {
            "prompt_text": prompt_text,
            "image": sample["image"],
            "question": sample["question_text"],
            "choices": sample["choices_text"],
            "caption": sample.get("caption_text", ""),
            "commonsense": commonsense_block,
            "label": sample["label"],
        }
        if images:
            entry["images"] = images
        if hint:
            entry["hint"] = hint
        if sample.get("id"):
            entry["id"] = sample["id"]
        if sample.get("question_type"):
            entry["question_type"] = sample["question_type"]
        if "raw_answer" in sample:
            entry["raw_answer"] = sample["raw_answer"]
        if sample.get("answers"):
            entry["answers"] = sample["answers"]
        if sample.get("ocr_tokens"):
            entry["ocr_tokens"] = sample["ocr_tokens"]

        prompt_data.append(entry)
    return prompt_data


# ------------------------------------------------------------------
# I/O helpers
# ------------------------------------------------------------------

def _load_preprocessed_pt(path: str):
    """Load a .pt dict; raise with a clear message if missing or corrupt."""
    data_path = Path(path)
    if not data_path.is_file():
        raise FileNotFoundError(f"Preprocessed data not found: {data_path.resolve()}")
    size = data_path.stat().st_size
    if size == 0:
        raise RuntimeError(
            f"Preprocessed file is empty (0 bytes): {data_path.resolve()}."
        )
    try:
        return torch.load(str(path), map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(str(path), map_location="cpu")
    except EOFError as e:
        raise RuntimeError(
            f"Cannot read {data_path.resolve()} ({size} bytes): corrupt or truncated .pt."
        ) from e


def _prompt_shard_path(output_path: Path, shard_idx: int, num_shards: int) -> Path:
    return (
        output_path.parent
        / f"{output_path.stem}_shard{shard_idx:02d}_of_{num_shards:02d}{output_path.suffix}"
    )


def _print_preview(prompt_data):
    if not prompt_data:
        return
    p = prompt_data[0]
    print(f"\n{'='*60}")
    print(f"  Sample question : {p['question'][:80]}...")
    if p["label"] >= 0 and p.get("choices"):
        print(f"  Ground truth    : {OPTION_LABELS[p['label']]}")
    elif p.get("answers"):
        print(f"  Ground truth    : {p['answers'][0]} (+ {len(p['answers'])-1} more)")
    else:
        print(f"  Ground truth    : (open-ended)")
    cs_preview = p.get("commonsense", "")[:120]
    print(f"  Commonsense     : {cs_preview}...")


# ------------------------------------------------------------------
# Main
# ------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Build VLM prompts from multistage cognitive retrieval."
    )
    parser.add_argument("--config", type=str, default="configs/default.yaml")

    parser.add_argument(
        "--data",
        nargs="+",
        default=None,
        help="One or more preprocessed .pt paths. Multiple paths require "
        "--output-shards N with N == number of paths.",
    )
    parser.add_argument("--dataset", type=str, default=None,
                        help="HuggingFace dataset ID (on-the-fly preprocess)")
    parser.add_argument("--dataset-name", type=str, default="scienceqa",
                        help="Adapter name: scienceqa | mmmu | aokvqa | okvqa | textvqa")
    parser.add_argument("--hf-config", type=str, default=None)
    parser.add_argument("--no-blip2", action="store_true")

    parser.add_argument("--split", type=str, default="test")
    parser.add_argument("--output", type=str, default="outputs/vlm_prompts.pt")
    parser.add_argument(
        "--output-shards",
        type=int,
        default=1,
        help="If > 1, process each --data file separately and write one VLM prompt .pt "
        "per file. Must equal len(--data).",
    )
    parser.add_argument("--limit", type=int, default=None,
                        help="Cap the number of samples processed.")
    parser.add_argument("--override", action="append", default=[],
                        help="Override config: section.key=value (repeatable)")
    args = parser.parse_args()

    if args.output_shards < 1:
        parser.error("--output-shards must be >= 1")
    if args.output_shards > 1 and not args.data:
        parser.error("--output-shards > 1 requires --data (list of preprocess shard .pt files).")
    if args.data and len(args.data) > 1 and args.output_shards == 1:
        parser.error(
            "Multiple --data paths require --output-shards N where N equals the number of files."
        )
    if args.data and args.output_shards > 1 and len(args.data) != args.output_shards:
        parser.error(
            f"--output-shards ({args.output_shards}) must equal number of --data files "
            f"({len(args.data)})."
        )
    if args.dataset and args.output_shards > 1:
        parser.error("On-the-fly --dataset mode does not support --output-shards > 1.")

    config = load_config(args.config)
    if args.override:
        apply_overrides(config, args.override)

    print("=" * 60)
    print("  MAGIC-VQA: Build VLM Prompts")
    print("=" * 60)

    output_base = Path(args.output)
    output_base.parent.mkdir(parents=True, exist_ok=True)

    key = SPLIT_MAP.get(args.split, args.split)

    # Source: single preprocessed .pt
    if args.data and args.output_shards == 1:
        print(f"\n[1/2] Loading preprocessed data from {args.data[0]}...")
        full_data = _load_preprocessed_pt(args.data[0])
        if key not in full_data:
            raise ValueError(f"Split '{key}' not found. Available: {list(full_data.keys())}")
        samples = full_data[key]
        if args.limit:
            samples = samples[: args.limit]
        print(f"  Loaded {len(samples)} samples (split={key})")

        print("\n[2/2] Building VLM prompts...")
        prompt_data = _build_prompt_data_list(samples)
        torch.save(prompt_data, output_base)
        print(f"\n  Saved {len(prompt_data)} VLM prompts to {output_base}")
        _print_preview(prompt_data)
        return

    # Source: multiple sharded .pt files
    if args.data and args.output_shards > 1:
        num = args.output_shards
        print(f"\n[1/2] Sharded mode: {num} preprocess files.")

        for shard_idx, data_path in enumerate(args.data):
            print(f"\n  --- Shard {shard_idx + 1}/{num}: {data_path} ---")
            full_data = _load_preprocessed_pt(data_path)
            if key not in full_data:
                raise ValueError(
                    f"Split '{key}' not in {data_path}. Available: {list(full_data.keys())}"
                )
            samples = full_data[key]

            print("  Building VLM prompts...")
            prompt_data = _build_prompt_data_list(samples)
            shard_out = _prompt_shard_path(output_base, shard_idx, num)
            torch.save(prompt_data, shard_out)
            print(f"  Saved {len(prompt_data)} prompts to {shard_out}")

        print("\n[2/2] All shards written.")
        try:
            first_shard = _prompt_shard_path(output_base, 0, num)
            try:
                pdat = torch.load(str(first_shard), map_location="cpu", weights_only=False)
            except TypeError:
                pdat = torch.load(str(first_shard), map_location="cpu")
            _print_preview(pdat)
        except Exception:
            pass
        return

    # Source: on-the-fly from HuggingFace
    if args.dataset:
        from tqdm import tqdm
        print(f"\n[1/3] Preprocessing from HuggingFace: {args.dataset}...")
        from encoders import EncoderManager
        from retrieval import FAISSIndex, CommonsenseRetriever
        from dataset import SampleBuilder, get_adapter

        encoder = EncoderManager(
            clip_model_id=config.encoder.clip_model_id,
            blip2_model_id=config.encoder.blip2_model_id,
            device=config.encoder.device,
            use_fp16=config.encoder.use_fp16,
            load_blip2=not args.no_blip2,
        )
        faiss_index = FAISSIndex(config.retrieval.index_path, config.retrieval.metadata_path)
        retriever = CommonsenseRetriever(
            faiss_index,
            k_retrieve_per_stage=config.retrieval.k_retrieve_per_stage,
            k_final_per_stage=config.retrieval.k_final_per_stage,
            tau=config.retrieval.tau,
            chain_boost=config.retrieval.chain_boost,
            alpha=config.retrieval.alpha,
        )
        sample_builder = SampleBuilder(encoder, retriever)
        adapter_fn = get_adapter(args.dataset_name)

        from datasets import load_dataset, concatenate_datasets

        if args.dataset_name == "mmmu" and (
            args.hf_config is None or args.hf_config.lower() == "all"
        ):
            print(f"  Loading all {len(MMMU_SUBJECTS)} MMMU subjects...")
            split_datasets = []
            for subj in MMMU_SUBJECTS:
                print(f"    {subj}...")
                ds = load_dataset(args.dataset, subj)
                if args.split in ds:
                    split_datasets.append(ds[args.split])
            raw_split = concatenate_datasets(split_datasets)
            print(f"  Combined: {len(raw_split)} samples")
        else:
            hf_dataset = load_dataset(args.dataset, args.hf_config)
            raw_split = hf_dataset[args.split]

        samples = []
        total = args.limit or len(raw_split)
        for i, item in tqdm(enumerate(raw_split), total=total, desc="Preprocessing"):
            if args.limit and i >= args.limit:
                break
            try:
                samples.append(sample_builder.build_sample(adapter_fn(item)))
            except Exception as e:
                print(f"  Error at sample {i}: {e}")
        print(f"  Preprocessed {len(samples)} samples")

        print("\n[2/3] Building VLM prompts...")
        prompt_data = _build_prompt_data_list(samples)

        print("\n[3/3] Saving...")
        torch.save(prompt_data, output_base)
        print(f"  Saved {len(prompt_data)} VLM prompts to {output_base}")
        _print_preview(prompt_data)
        return

    parser.error("Provide either --data or --dataset")


if __name__ == "__main__":
    main()
