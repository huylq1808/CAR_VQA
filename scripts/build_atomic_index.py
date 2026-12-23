"""
Build a CLIP FAISS index over ATOMIC2020 commonsense knowledge.

Loads ATOMIC2020 triplets (train/dev/test TSV files), verbalizes each
triplet into a natural-language sentence, embeds the sentences with CLIP,
and writes a FAISS inner-product index plus an id-to-text metadata CSV.

Usage:
    python scripts/build_atomic_index.py \
        --data-dir data/atomic2020_data-feb2021 \
        --output-dir data \
        --clip-model openai/clip-vit-large-patch14 \
        --batch-size 32
"""

import argparse
import os

import faiss
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from tqdm import tqdm
from transformers import CLIPModel, CLIPProcessor


RELATION_TEMPLATES = {
    # Physical entity
    "ObjectUse": "is used for",
    "AtLocation": "is at",
    "MadeUpOf": "is made up of",
    "HasProperty": "can be",
    "CapableOf": "is capable of",
    "Desires": "desires",
    "NotDesires": "does not desire",

    # Event-centered
    "isAfter": "occurs after",
    "HasSubEvent": "has sub-event",
    "isBefore": "occurs before",
    "HinderedBy": "is hindered by",
    "Causes": "causes",

    # Social interaction (X)
    "xNeed": "then someone needs",
    "xAttr": "then someone has attributes",
    "xEffect": "then someone has the effect",
    "xReact": "then someone reacts with",
    "xWant": "then someone wants",
    "xIntent": "then someone intends",

    # Social interaction (O)
    "oEffect": "then the effect on another is",
    "oReact": "then another reacts with",
    "oWant": "then another one wants",

    # Special
    "xReason": "is because someone",
    "isFilledBy": "is filled by",
}

INVALID_TAILS = {"none", "null", "na", ""}


def normalize_person_tokens(text: str) -> str:
    """Replace ATOMIC PersonX/PersonY placeholders with readable pronouns."""
    if not isinstance(text, str):
        return ""
    text = text.replace("PersonX's", "Someone's").replace("PersonX", "Someone")
    text = text.replace("PersonY's", "Another one's").replace("PersonY", "Another")
    return text.strip()


def valid_tail(tail: str) -> bool:
    """Reject empty or placeholder tails."""
    return isinstance(tail, str) and tail.strip().lower() not in INVALID_TAILS


def build_atomic_sentence(row) -> str:
    """Verbalize a (head, relation, tail) triplet into a sentence."""
    rel = row["relation"]
    if rel not in RELATION_TEMPLATES:
        return None

    head = normalize_person_tokens(row["head"])
    tail = normalize_person_tokens(row["tail"])
    if not valid_tail(tail):
        return None

    phrase = RELATION_TEMPLATES[rel]

    if rel == "xReason":
        return f"{head} because {tail}"
    if rel.startswith(("x", "o")):
        return f"{head}, {phrase} {tail}"
    return f"{head} {phrase} {tail}"


def load_triplets(data_dir: str) -> pd.DataFrame:
    """Load and concatenate the ATOMIC2020 TSV splits."""
    frames = []
    for name in ["train.tsv", "dev.tsv", "test.tsv"]:
        path = os.path.join(data_dir, name)
        df = pd.read_csv(
            path, sep="\t", names=["head", "relation", "tail"], on_bad_lines="skip"
        )
        frames.append(df)
    raw = pd.concat(frames, ignore_index=True)
    print(f"[INFO] Raw triplets: {len(raw):,}")
    return raw


def verbalize(raw: pd.DataFrame) -> pd.DataFrame:
    """Verbalize triplets and drop invalid/duplicate sentences."""
    raw["text"] = raw.apply(build_atomic_sentence, axis=1)
    df = raw.dropna(subset=["text"]).copy()

    before = len(df)
    df.drop_duplicates(subset=["text"], inplace=True)
    print(f"[INFO] After transform: {before:,}")
    print(f"[INFO] After dedup: {len(df):,}")
    return df


class CLIPTextEmbedder:
    """Minimal CLIP text embedder for index building."""

    def __init__(self, model_id: str, device: str):
        self.device = device
        self.processor = CLIPProcessor.from_pretrained(model_id)
        self.model = CLIPModel.from_pretrained(
            model_id,
            torch_dtype=torch.float16 if device == "cuda" else torch.float32,
        )
        self.model.to(device)
        self.model.eval()

    @torch.no_grad()
    def embed(self, texts) -> np.ndarray:
        inputs = self.processor(
            text=texts, return_tensors="pt",
            padding=True, truncation=True, max_length=77,
        )
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        outputs = self.model.get_text_features(**inputs)
        if isinstance(outputs, torch.Tensor):
            emb = outputs
        elif hasattr(outputs, "text_embeds"):
            emb = outputs.text_embeds
        elif hasattr(outputs, "pooler_output"):
            emb = outputs.pooler_output
        else:
            emb = outputs[0]
        emb = F.normalize(emb, dim=1)
        return emb.cpu().detach().numpy()


def embed_dataframe(embedder: CLIPTextEmbedder, df: pd.DataFrame, batch_size: int) -> np.ndarray:
    """Embed all sentences in the dataframe in batches."""
    dim = embedder.model.config.projection_dim
    embeddings = np.empty((len(df), dim), dtype=np.float32)

    for i in tqdm(range(0, len(df), batch_size), desc="Embedding ATOMIC"):
        texts = df["text"].iloc[i:i + batch_size].tolist()
        embeddings[i:i + batch_size] = embedder.embed(texts)

    return embeddings


def main():
    parser = argparse.ArgumentParser(
        description="Build a CLIP FAISS index over ATOMIC2020 commonsense knowledge."
    )
    parser.add_argument(
        "--data-dir", required=True,
        help="Directory containing train.tsv, dev.tsv, test.tsv",
    )
    parser.add_argument(
        "--output-dir", required=True,
        help="Directory to write atomic_clip.index and id2text.csv",
    )
    parser.add_argument("--clip-model", default="openai/clip-vit-large-patch14")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    index_path = os.path.join(args.output_dir, "atomic_clip.index")
    mapping_path = os.path.join(args.output_dir, "id2text.csv")

    print(f"[INFO] Loading CLIP model: {args.clip_model} (device={args.device})")
    embedder = CLIPTextEmbedder(args.clip_model, args.device)

    raw = load_triplets(args.data_dir)
    df = verbalize(raw)
    del raw

    embeddings = embed_dataframe(embedder, df, args.batch_size)
    del embedder

    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings)
    del embeddings
    print(f"[INFO] FAISS index size: {index.ntotal}")

    faiss.write_index(index, index_path)
    df.to_csv(mapping_path, index_label="id")
    print(f"[INFO] Index saved to  {index_path}")
    print(f"[INFO] Mapping saved to {mapping_path}")


if __name__ == "__main__":
    main()
