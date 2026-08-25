"""FAISS index management for commonsense knowledge retrieval."""

import faiss
import numpy as np
import pandas as pd
from pathlib import Path


COGNITIVE_STAGE_MAP = {
    # Stage 1: Perceptual Anchoring
    "ObjectUse": "Stage1_Perceptual",
    "AtLocation": "Stage1_Perceptual",
    "MadeUpOf": "Stage1_Perceptual",
    "HasProperty": "Stage1_Perceptual",
    "CapableOf": "Stage1_Perceptual",
    "isFilledBy": "Stage1_Perceptual",
    "PE": "Stage1_Perceptual",

    # Stage 2: Event Dynamics
    "Causes": "Stage2_Dynamics",
    "HinderedBy": "Stage2_Dynamics",
    "IsAfter": "Stage2_Dynamics",
    "IsBefore": "Stage2_Dynamics",
    "HasSubEvent": "Stage2_Dynamics",
    "xNeed": "Stage2_Dynamics",
    "xAttr": "Stage2_Dynamics",
    "xEffect": "Stage2_Dynamics",
    "xReason": "Stage2_Dynamics",
    "EC": "Stage2_Dynamics",

    # Stage 3: Causal & Social Inference
    "Desires": "Stage3_Inference",
    "NotDesires": "Stage3_Inference",
    "xIntent": "Stage3_Inference",
    "xWant": "Stage3_Inference",
    "xReact": "Stage3_Inference",
    "oEffect": "Stage3_Inference",
    "oReact": "Stage3_Inference",
    "oWant": "Stage3_Inference",
    "SI": "Stage3_Inference",
}


def load_atomic_metadata(metadata_path: str) -> pd.DataFrame:
    """Load metadata and assign cognitive stage labels."""
    if not Path(metadata_path).exists():
        raise FileNotFoundError(f"Metadata not found: {metadata_path}")

    df = pd.read_csv(metadata_path)

    if "relation" in df.columns:
        df["cognitive_stage"] = df["relation"].apply(
            lambda x: COGNITIVE_STAGE_MAP.get(x, "Stage1_Perceptual")
        )
    else:
        df["cognitive_stage"] = "Stage1_Perceptual"

    return df


class FAISSIndex:
    """FAISS index wrapper for commonsense knowledge retrieval."""

    def __init__(self, index_path: str, metadata_path: str):
        if not Path(index_path).exists():
            raise FileNotFoundError(f"FAISS index not found: {index_path}")

        print(f"[INFO] Loading FAISS index from {index_path}...")
        self.index = faiss.read_index(index_path)
        self.dimension = self.index.d

        print(f"[INFO] Loading metadata from {metadata_path}...")
        self.metadata = load_atomic_metadata(metadata_path)
        print(f"[INFO] Loaded {len(self.metadata)} entries.")

    def search(self, query_emb: np.ndarray, top_k: int = 1000) -> pd.DataFrame:
        """Coarse search for candidate commonsense entries."""
        if query_emb.ndim == 1:
            query_emb = query_emb.reshape(1, -1)
        query_emb = query_emb.astype(np.float32)

        scores, indices = self.index.search(query_emb, top_k)

        rows = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0 or idx >= len(self.metadata):
                continue

            row_data = self.metadata.iloc[idx]
            try:
                emb = self.index.reconstruct(int(idx))
            except (AttributeError, RuntimeError):
                emb = np.zeros(self.dimension)

            rows.append({
                "text": row_data.get("text", ""),
                "relation": row_data.get("relation", "Unknown"),
                "cognitive_stage": row_data.get("cognitive_stage", "Stage1_Perceptual"),
                "score": float(score),
                "embedding": emb,
            })

        return pd.DataFrame(rows)
