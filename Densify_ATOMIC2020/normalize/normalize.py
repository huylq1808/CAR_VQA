from __future__ import annotations

import argparse
import csv
import json
import re
from collections import Counter
from pathlib import Path
from typing import Dict, Iterable, Tuple

SOCIAL_RELATIONS = {
    "xNeed", "xIntent", "xEffect", "xWant", "xReact", "xAttr",
    "oEffect", "oWant", "oReact",
}

TEMPORAL_EVENT_RELATIONS = {
    "IsBefore", "IsAfter", "HasSubEvent", "Causes", "HinderedBy", "xReason",
}

PHYSICAL_ENTITY_RELATIONS = {
    "ObjectUse", "AtLocation", "MadeUpOf", "HasProperty",
    "Desires", "NotDesires", "CapableOf", "isFilledBy",
}

ALL_RELATIONS = SOCIAL_RELATIONS | TEMPORAL_EVENT_RELATIONS | PHYSICAL_ENTITY_RELATIONS

RELATION_ALIASES = {
    "isBefore": "IsBefore",
    "isAfter": "IsAfter",
}

PLACEHOLDER_MAP = {
    "PersonX": "<personx>",
    "PersonY": "<persony>",
    "PersonZ": "<personz>",
    "Personx": "<personx>",
    "Persony": "<persony>",
    "Personz": "<personz>",
}

NULL_LIKE_VALUES = {
    "",
    "none",
    "null",
    "na",
    "n/a",
    "n.a.",
    "n.a",
    "not applicable",
    "not_applicable",
    "nil",
}

EXACT_BLANK_SLOT_VALUES = re.compile(r"^_{2,}$")
INLINE_BLANK_SLOT_VALUES = re.compile(r"_{2,}")

def basic_clean(text: str) -> str:
    if text is None:
        return ""
    text = str(text).strip()
    text = re.sub(r"\s+", " ", text)
    text = text.replace(" ,", ",").replace(" .", ".")
    text = text.replace(" n't", "n't")
    text = re.sub(r"\s+([,.;:!?])", r"\1", text)
    return text.strip()

def is_null_like(value: str) -> bool:
    return basic_clean(value).lower() in NULL_LIKE_VALUES

def is_exact_blank_slot(value: str) -> bool:
    return bool(EXACT_BLANK_SLOT_VALUES.match(basic_clean(value)))

def normalize_relation_name(relation: str) -> str:
    relation = basic_clean(relation)
    return RELATION_ALIASES.get(relation, relation)

def normalize_person_placeholders(text: str) -> str:
    text = basic_clean(text)

    for src, tgt in PLACEHOLDER_MAP.items():
        text = re.sub(rf"\b{re.escape(src)}\b", tgt, text)

    text = re.sub(r"\bperson x\b", "<personx>", text, flags=re.IGNORECASE)
    text = re.sub(r"\bperson y\b", "<persony>", text, flags=re.IGNORECASE)
    text = re.sub(r"\bperson z\b", "<personz>", text, flags=re.IGNORECASE)
    return basic_clean(text)

def normalize_blank_slots(text: str, blank_policy: str) -> str:
    text = basic_clean(text)

    if blank_policy == "keep":
        return text
    if blank_policy == "something":
        text = INLINE_BLANK_SLOT_VALUES.sub("something", text)
    elif blank_policy == "remove":
        text = INLINE_BLANK_SLOT_VALUES.sub("", text)
    else:
        raise ValueError(f"Unknown blank_policy: {blank_policy}")

    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"\s+([,.;:!?])", r"\1", text)
    return basic_clean(text)

def normalize_placeholders(text: str, blank_policy: str) -> str:
    text = normalize_person_placeholders(text)
    text = normalize_blank_slots(text, blank_policy=blank_policy)
    return basic_clean(text)

def strip_leading_to(text: str) -> str:
    return re.sub(r"^to\s+", "", basic_clean(text), flags=re.IGNORECASE).strip()

def starts_with_placeholder(text: str) -> bool:
    return bool(re.match(r"^<person[xyz]>(?=$|[\s'])", basic_clean(text)))

def starts_with_pronoun_or_subject(text: str) -> bool:
    return bool(re.match(
        r"^(<person[xyz]>(?=$|[\s'])"
        r"|(he|she|they|someone|somebody|people|person|"
        r"the|a|an|it|this|that|there|we|you|i)\b)",
        basic_clean(text), flags=re.IGNORECASE))

def read_tsv(path: Path) -> Iterable[Tuple[int, list[str]]]:
    with path.open("r", encoding="utf-8") as f:
        reader = csv.reader(f, delimiter="\t")
        for line_no, row in enumerate(reader, start=1):
            yield line_no, row

def get_drop_reason(raw_head: str, relation: str, raw_tail: str, parse_error: str = "") -> str:
    if parse_error:
        return f"parse_error:{parse_error}"

    relation = normalize_relation_name(relation)

    if is_null_like(raw_head):
        return "empty_or_null_head"
    if is_null_like(relation):
        return "empty_or_null_relation"
    if relation not in ALL_RELATIONS:
        return "unknown_relation"
    if is_null_like(raw_tail):
        return "null_tail"
    if is_exact_blank_slot(raw_tail):
        return "blank_slot_tail"
    return ""

def ensure_personx_state(tail: str, copula: str = "is") -> str:
    tail = basic_clean(tail)
    if starts_with_placeholder(tail):
        return tail
    if re.match(r"^(is|are|was|were|feels|feel|felt)\b", tail, flags=re.IGNORECASE):
        return f"<personx> {tail}"
    return f"<personx> {copula} {tail}"

def ensure_persony_state(tail: str, copula: str = "is") -> str:
    tail = basic_clean(tail)
    if starts_with_placeholder(tail):
        return tail
    if re.match(r"^(is|are|was|were|feels|feel|felt)\b", tail, flags=re.IGNORECASE):
        return f"<persony> {tail}"
    return f"<persony> {copula} {tail}"

def ensure_personx_wants(tail: str) -> str:
    tail = basic_clean(tail)
    if starts_with_placeholder(tail):
        return tail
    if re.match(r"^(wants|want|wanted)\b", tail, flags=re.IGNORECASE):
        return f"<personx> {tail}"
    if re.match(r"^(is|are|was|were|feels|feel|felt|has|have|had)\b", tail, flags=re.IGNORECASE):
        return f"<personx> {tail}"
    if tail.lower().startswith("to "):
        return f"<personx> wants {tail}"
    return f"<personx> wants to {strip_leading_to(tail)}"

def ensure_persony_wants(tail: str) -> str:
    tail = basic_clean(tail)
    if starts_with_placeholder(tail):
        return tail
    if re.match(r"^(wants|want|wanted)\b", tail, flags=re.IGNORECASE):
        return f"<persony> {tail}"
    if re.match(r"^(is|are|was|were|feels|feel|felt|has|have|had)\b", tail, flags=re.IGNORECASE):
        return f"<persony> {tail}"
    if tail.lower().startswith("to "):
        return f"<persony> wants {tail}"
    return f"<persony> wants to {strip_leading_to(tail)}"

def ensure_personx_event(tail: str) -> str:
    tail = basic_clean(tail)
    if starts_with_pronoun_or_subject(tail):
        return tail
    return f"<personx> {strip_leading_to(tail)}"

def ensure_persony_event(tail: str) -> str:
    tail = basic_clean(tail)
    if starts_with_pronoun_or_subject(tail):
        return tail
    return f"<persony> {strip_leading_to(tail)}"

def normalize_head(raw_head: str, blank_policy: str) -> str:
    return normalize_placeholders(raw_head, blank_policy=blank_policy)

def normalize_tail(raw_tail: str, relation: str, blank_policy: str) -> Tuple[str, str]:
    relation = normalize_relation_name(relation)
    tail = normalize_placeholders(raw_tail, blank_policy=blank_policy)

    if is_null_like(tail) or is_exact_blank_slot(tail):
        return "", "empty_after_placeholder_normalization"

    if relation == "xReact":
        return ensure_personx_state(tail), "xReact_personx_state"
    if relation == "oReact":
        return ensure_persony_state(tail), "oReact_persony_state"
    if relation == "xAttr":
        return ensure_personx_state(tail), "xAttr_personx_attribute"
    if relation == "xWant":
        return ensure_personx_wants(tail), "xWant_personx_wants"
    if relation == "oWant":
        return ensure_persony_wants(tail), "oWant_persony_wants"
    if relation == "xNeed":
        return ensure_personx_event(tail), "xNeed_personx_prerequisite"
    if relation == "xIntent":
        return ensure_personx_wants(tail), "xIntent_personx_intention"
    if relation == "xEffect":
        return ensure_personx_event(tail), "xEffect_personx_effect"
    if relation == "oEffect":
        return ensure_persony_event(tail), "oEffect_persony_effect"

    if relation in TEMPORAL_EVENT_RELATIONS:
        if starts_with_pronoun_or_subject(tail):
            return tail, f"{relation}_event_preserve_subject"
        return ensure_personx_event(tail), f"{relation}_event_subject_recovered"

    if relation in PHYSICAL_ENTITY_RELATIONS:
        return tail, f"{relation}_entity_phrase_preserved"

    return tail, "unknown_relation_basic_only"

def normalize_split(
    split: str,
    input_path: Path,
    output_path: Path,
    blank_policy: str,
    drop_duplicates: bool,
) -> Dict[str, object]:
    rows: list[dict[str, str]] = []
    seen: set[tuple[str, str, str]] = set()
    drop_reasons = Counter()
    relation_counts = Counter()
    rule_counts = Counter()

    raw_rows = 0

    for line_no, row in read_tsv(input_path):
        raw_rows += 1

        parse_error = ""
        if len(row) != 3:
            parse_error = f"expected_3_columns_got_{len(row)}"
            raw_head = row[0] if len(row) > 0 else ""
            relation = row[1] if len(row) > 1 else ""
            raw_tail = row[2] if len(row) > 2 else ""
        else:
            raw_head, relation, raw_tail = row

        raw_head = basic_clean(raw_head)
        relation = normalize_relation_name(relation)
        raw_tail = basic_clean(raw_tail)

        drop_reason = get_drop_reason(raw_head, relation, raw_tail, parse_error)
        if drop_reason:
            drop_reasons[drop_reason] += 1
            continue

        dedup_key = (raw_head, relation, raw_tail)
        if drop_duplicates and dedup_key in seen:
            drop_reasons["duplicate_exact_within_split"] += 1
            continue
        seen.add(dedup_key)

        head = normalize_head(raw_head, blank_policy=blank_policy)
        tail, rule = normalize_tail(raw_tail, relation, blank_policy=blank_policy)

        if head == "" or tail == "":
            drop_reasons["empty_after_normalization"] += 1
            continue

        rows.append({"head": head, "relation": relation, "tail": tail})
        relation_counts[relation] += 1
        rule_counts[rule] += 1

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["head", "relation", "tail"])
        writer.writeheader()
        writer.writerows(rows)

    return {
        "input_file": str(input_path),
        "output_file": str(output_path),
        "raw_rows": raw_rows,
        "kept_rows": len(rows),
        "dropped_rows": sum(drop_reasons.values()),
        "drop_reasons": dict(sorted(drop_reasons.items())),
        "relation_counts": dict(sorted(relation_counts.items())),
        "normalization_rule_counts": dict(sorted(rule_counts.items())),
    }

def run(input_dir: Path, output_dir: Path, blank_policy: str, drop_duplicates: bool) -> None:
    input_dir = input_dir.resolve()
    output_dir = output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    report: Dict[str, object] = {
        "input_dir": str(input_dir),
        "output_dir": str(output_dir),
        "blank_policy": blank_policy,
        "drop_duplicates_within_split": drop_duplicates,
        "note": "Splits are normalized independently. No train/dev/test merge is performed.",
        "splits": {},
    }

    for split in ["train", "dev", "test"]:
        input_path = input_dir / f"{split}.tsv"
        if not input_path.exists():
            raise FileNotFoundError(f"Missing expected file: {input_path}")

        output_path = output_dir / f"{split}.csv"
        split_report = normalize_split(
            split=split,
            input_path=input_path,
            output_path=output_path,
            blank_policy=blank_policy,
            drop_duplicates=drop_duplicates,
        )
        report["splits"][split] = split_report
        print(f"[OK] {split}: {split_report['kept_rows']} rows -> {output_path}")

    report_path = output_dir / "report.json"
    with report_path.open("w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(f"[OK] report -> {report_path}")

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Normalize ATOMIC2020 train/dev/test TSV files into split-safe CSV files."
    )
    parser.add_argument(
        "--input_dir",
        type=Path,
        default=Path("data/atomic2020"),
        help="Folder containing train.tsv, dev.tsv, test.tsv. Default: data/atomic2020",
    )
    parser.add_argument(
        "--output_dir",
        type=Path,
        default=Path("data/normalize"),
        help="Output folder. Default: data/normalize",
    )
    parser.add_argument(
        "--blank_policy",
        choices=["something", "remove", "keep"],
        default="something",
        help="How to handle inline blank slots '___'. Default: something",
    )
    parser.add_argument(
        "--keep_duplicates",
        action="store_true",
        help="Keep exact duplicate triples within each split. Default: drop duplicates within each split.",
    )
    args = parser.parse_args()

    run(
        input_dir=args.input_dir,
        output_dir=args.output_dir,
        blank_policy=args.blank_policy,
        drop_duplicates=not args.keep_duplicates,
    )

if __name__ == "__main__":
    main()

