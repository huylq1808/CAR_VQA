"""
Cognitive-Aware Commonsense Retriever with multistage retrieval,
spreading activation, and alpha-tuning query interpolation.
"""

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from typing import Dict, List, Optional, Tuple

from .faiss_index import FAISSIndex


class CommonsenseRetriever:
    """
    Cognitive-Aware Retriever with multistage retrieval, spreading
    activation, and alpha-tuning query interpolation.

    Each call to :meth:`retrieve` runs a full three-stage cognitive
    retrieval chain (Perceptual -> Dynamics -> Inference) for a single
    query embedding.
    """

    def __init__(
        self,
        faiss_index: FAISSIndex,
        k_retrieve_per_stage: int = 500,
        k_final_per_stage: int = 3,
        tau: float = 0.05,
        chain_boost: float = 0.5,
        alpha: float = 0.6,
        device: str = "cpu",
    ):
        self.index = faiss_index
        self.k_retrieve_per_stage = k_retrieve_per_stage
        self.k_final_per_stage = k_final_per_stage
        self.tau = tau
        self.chain_boost = chain_boost
        self.alpha = alpha
        self.device = device

    def retrieve(self, query_emb: np.ndarray) -> pd.DataFrame:
        final_results = []
        previous_embs = None
        exclude_indices: list = []
        stages = ["Stage1_Perceptual", "Stage2_Dynamics", "Stage3_Inference"]

        original_query_tensor = torch.tensor(query_emb, dtype=torch.float32).to(self.device)
        original_query_tensor = F.normalize(original_query_tensor, p=2, dim=1).squeeze()

        current_search_emb = query_emb.copy()

        for rank, stage_name in enumerate(stages):
            retrieved_df = self.index.search(current_search_emb, self.k_retrieve_per_stage)

            if retrieved_df.empty or "embedding" not in retrieved_df.columns:
                previous_embs = None
                continue

            mask = (retrieved_df["cognitive_stage"] == stage_name) & (
                ~retrieved_df.index.isin(exclude_indices)
            )
            stage_candidates = retrieved_df[mask].copy()

            if stage_candidates.empty:
                previous_embs = None
                continue

            candidate_embs = torch.tensor(
                np.stack(stage_candidates["embedding"].values), dtype=torch.float32
            ).to(self.device)
            candidate_embs = F.normalize(candidate_embs, p=2, dim=1)

            selected_df, selected_embs_tensor = self._process_stage(
                stage_candidates=stage_candidates,
                candidate_embs=candidate_embs,
                previous_embs=previous_embs,
                top_k=self.k_final_per_stage,
            )

            if not selected_df.empty:
                selected_df["stage_rank"] = rank
                final_results.append(selected_df)
                exclude_indices.extend(selected_df.index.tolist())

                previous_embs = selected_embs_tensor

                # Cognitive shift with alpha interpolation
                mean_context_emb = torch.mean(selected_embs_tensor, dim=0)
                mean_context_emb = F.normalize(mean_context_emb, p=2, dim=0)

                new_search_tensor = (
                    self.alpha * original_query_tensor
                    + (1.0 - self.alpha) * mean_context_emb
                )
                new_search_tensor = F.normalize(new_search_tensor, p=2, dim=0)
                current_search_emb = new_search_tensor.cpu().numpy().reshape(1, -1)
            else:
                previous_embs = None
                current_search_emb = query_emb.copy()

        if not final_results:
            return pd.DataFrame()

        final_df = pd.concat(final_results)
        return final_df.sort_values(
            ["stage_rank", "chained_score"], ascending=[True, False]
        ).reset_index(drop=True)

    def _process_stage(
        self,
        stage_candidates: pd.DataFrame,
        candidate_embs: torch.Tensor,
        previous_embs: Optional[torch.Tensor],
        top_k: int,
    ) -> Tuple[pd.DataFrame, Optional[torch.Tensor]]:
        original_scores = torch.tensor(
            stage_candidates["score"].values, dtype=torch.float32
        ).to(self.device)
        final_scores = original_scores

        if previous_embs is not None and len(previous_embs) > 0:
            sim_matrix = torch.mm(candidate_embs, previous_embs.t())
            max_sim_prev, _ = torch.max(sim_matrix, dim=1)
            max_sim_prev = torch.clamp(max_sim_prev, min=0.0)

            boost_factor = 1.0 + (self.chain_boost * max_sim_prev)
            final_scores = original_scores * boost_factor

        stage_candidates = stage_candidates.copy()
        stage_candidates["chained_score"] = final_scores.cpu().numpy()

        filtered_candidates = stage_candidates[
            stage_candidates["chained_score"] >= self.tau
        ]

        if filtered_candidates.empty:
            return pd.DataFrame(), None

        selected = filtered_candidates.sort_values(
            "chained_score", ascending=False
        ).head(top_k)

        selected_positions = [
            stage_candidates.index.get_loc(idx) for idx in selected.index
        ]
        selected_embs_out = candidate_embs[selected_positions]

        return selected, selected_embs_out

    def get_structured_text(self, df: pd.DataFrame) -> Dict[int, List[str]]:
        """Return text grouped by stage rank for the prompt builder."""
        if df is None or df.empty:
            return {}

        result: Dict[int, List[str]] = {}
        for _, row in df.iterrows():
            stage_rank = row.get("stage_rank", 0)
            text = row.get("text", "").strip()
            if stage_rank not in result:
                result[stage_rank] = []
            result[stage_rank].append(text)
        return result

    def get_text_with_relevance(self, df: pd.DataFrame) -> List[str]:
        """Get formatted text list with relevance and stage tags."""
        if df is None or df.empty:
            return []

        score_col = "chained_score" if "chained_score" in df.columns else "score"
        scores = df[score_col].values

        if len(scores) > 1:
            mu, sigma = scores.mean(), scores.std()
            high_thresh = mu + sigma / 2
            low_thresh = mu - sigma / 2
        else:
            high_thresh, low_thresh = 0, 0

        display_map = {
            "Stage1_Perceptual": "[Obs]",
            "Stage2_Dynamics": "[Dyn]",
            "Stage3_Inference": "[Inf]",
        }

        formatted = []
        for _, row in df.iterrows():
            text = str(row.get("text", "")).strip()
            s = row.get(score_col, 0.0)
            stage = row.get("cognitive_stage", "")

            if s >= high_thresh:
                rel = "(Highly Relevant)"
            elif s < low_thresh:
                rel = "(Somewhat Relevant)"
            else:
                rel = "(Relevant)"

            prefix = display_map.get(stage, "")
            formatted.append(f"{prefix} {text} {rel}".strip())

        return formatted
