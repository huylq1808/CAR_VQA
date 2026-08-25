"""
Dataset adapters for the MAGIC-VQA pipeline.

Each adapter normalizes a raw HuggingFace dataset row into the standard format:
    {
        "question": str,
        "choices": list[str],
        "answer": int,          # MC index, or -1 for open-ended / no single index
        "image": PIL.Image | None,
        "images": list[tuple[int, PIL.Image]] | None,  # (index, img) for multi-image
        "id": str,             # optional dataset sample ID for evaluation export
        "question_type": str,  # optional: "multiple-choice" | "open" | ...
        "raw_answer": str,     # optional: MMMU open-ended letter / string
        "answers": list[str],  # optional: multi-annotator GT (open-ended eval only)
        "ocr_tokens": list[str],  # optional: if present, fed to VLM prompts
    }

Datasets without ``answers`` / ``ocr_tokens`` simply omit those keys; SampleBuilder
only copies them when present, so other adapters are unaffected.
"""

import ast
import json
from typing import Any, Callable, Dict


def adapt_scienceqa(item: Dict[str, Any]) -> Dict[str, Any]:
    """ScienceQA adapter (passthrough — already in the expected format)."""
    return {
        "question": item["question"],
        "choices": item.get("choices", []),
        "answer": item.get("answer", 0),
        "image": item.get("image"),
    }


def adapt_mmmu(item: Dict[str, Any]) -> Dict[str, Any]:
    """
    MMMU adapter.

    Key differences from ScienceQA:
      - ``options`` is a JSON-encoded string  → parse with ast.literal_eval
      - ``answer`` is a letter ("A", "B", …) → convert to int index
      - Images live in ``image_1`` … ``image_7`` → collect ALL non-None
      - ``question`` contains ``<image N>`` placeholders (preserved for VLM)
      - Passes through ``id`` and ``question_type`` for evaluation
    """
    raw_options = item.get("options", "[]")
    if isinstance(raw_options, str):
        try:
            choices = ast.literal_eval(raw_options)
        except (ValueError, SyntaxError):
            choices = json.loads(raw_options)
    else:
        choices = list(raw_options)

    raw_answer = str(item.get("answer", "A")).strip()
    if raw_answer.isalpha() and len(raw_answer) == 1:
        answer_idx = ord(raw_answer.upper()) - ord("A")
    else:
        try:
            answer_idx = int(raw_answer)
        except (ValueError, TypeError):
            answer_idx = -1

    question_type = item.get("question_type", "multiple-choice")

    images = []
    for i in range(1, 8):
        img = item.get(f"image_{i}")
        if img is not None:
            images.append((i, img))

    question = item.get("question", "")

    result = {
        "question": question,
        "choices": choices,
        "answer": answer_idx,
        "image": images[0][1] if images else None,
        "images": images,
        "id": item.get("id", ""),
        "question_type": question_type,
    }
    if question_type != "multiple-choice":
        result["raw_answer"] = raw_answer

    return result


def adapt_okvqa(item: Dict[str, Any]) -> Dict[str, Any]:
    """
    OK-VQA adapter.

    OK-VQA is open-ended with no predefined choices. Returns empty choices
    and answer=-1.
    """
    return {
        "question": item.get("question", ""),
        "choices": [],
        "answer": -1,
        "image": item.get("image"),
    }


def adapt_aokvqa(item: Dict[str, Any]) -> Dict[str, Any]:
    """
    A-OKVQA adapter.

    Key difference from ScienceQA:
      - Answer index is stored in ``correct_choice_idx`` instead of ``answer``.
    """
    return {
        "question": item["question"],
        "choices": item.get("choices", []),
        "answer": int(item.get("correct_choice_idx", 0)),
        "image": item.get("image"),
    }


def adapt_textvqa(item: Dict[str, Any]) -> Dict[str, Any]:
    """
    TextVQA adapter.

    TextVQA is open-ended with 10 human-annotated answers per question.
    Key fields:
      - ``answers``: list of 10 GT answer strings (used for VQA accuracy metric)
      - ``ocr_tokens``: OCR text detected in the image (fed to VLM prompts)
      - ``question_id``: unique integer ID for evaluation
    """
    return {
        "question": item.get("question", ""),
        "choices": [],
        "answer": -1,
        "image": item.get("image"),
        "id": str(item.get("question_id", "")),
        "question_type": "open",
        "answers": item.get("answers", []),
        "ocr_tokens": item.get("ocr_tokens", []),
    }


ADAPTERS: Dict[str, Callable[[Dict[str, Any]], Dict[str, Any]]] = {
    "scienceqa": adapt_scienceqa,
    "mmmu": adapt_mmmu,
    "okvqa": adapt_okvqa,
    "aokvqa": adapt_aokvqa,
    "textvqa": adapt_textvqa,
}


def get_adapter(name: str) -> Callable[[Dict[str, Any]], Dict[str, Any]]:
    """Return the adapter for *name*, falling back to scienceqa."""
    return ADAPTERS.get(name.lower(), adapt_scienceqa)
