from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
import pytorch_lightning as pl
from torch.optim import AdamW
from torchmetrics.classification import MulticlassAccuracy, MulticlassF1Score, BinaryF1Score, BinaryAccuracy
from transformers import AutoModel, get_linear_schedule_with_warmup

class PairRelationScoringModel(pl.LightningModule):
    """Pair-based relation scorer for Dense-ATOMIC2020.

    The model keeps the external task unchanged:
        (head, tail) -> NoLink / active relation

    Two training modes are supported:

    1) Closed-set mode (loss_type in {"bce", "ce"}):
       one logit is learned for every active label, including NoLink.

    2) Open-set mode (loss_type == "open_set"):
       the model learns prototypes only for positive relations. NoLink is not a
       learned relation prototype; it is produced by rejection when no relation
       score is above the inference threshold. Training uses one unified loss:
           CE over positive relation examples
           + reject loss for NoLink examples.

    This remains a predictor, not a verifier:
        (head, tail) -> relation/NoLink
    not:
        (head, relation, tail) -> true/false
    """

    def __init__(
        self,
        config,
        label_to_id: dict[str, int],
        pos_weight: torch.Tensor | None = None,
        relation_class_weight: torch.Tensor | None = None,
        relation_log_prior: torch.Tensor | None = None,
    ):
        super().__init__()
        self.config_obj = config
        self.label_to_id = dict(label_to_id)
        self.id_to_label = {v: k for k, v in self.label_to_id.items()}
        self.num_labels = len(self.label_to_id)
        self.no_link_id = self.label_to_id.get(getattr(config, "no_link_label", "NoLink"), 0)
        self.save_hyperparameters(ignore=["pos_weight", "relation_class_weight", "relation_log_prior"])

        self.loss_type = str(getattr(config, "loss_type", "bce")).lower()
        self.is_open_set = self.loss_type == "open_set"
        self.is_hybrid = self.loss_type == "hybrid"
        self.label_smoothing = float(getattr(config, "label_smoothing", 0.0))

        self.encoder = AutoModel.from_pretrained(
            config.model_name,
            trust_remote_code=bool(getattr(config, "trust_remote_code", False)),
        )
        if bool(getattr(config, "gradient_checkpointing", False)) and hasattr(self.encoder, "gradient_checkpointing_enable"):
            self.encoder.gradient_checkpointing_enable()

        hidden_size = int(self.encoder.config.hidden_size)
        scoring_dim = int(config.scoring_dim or hidden_size)
        self.pooling = str(getattr(config, "pooling", "cls"))
        self.normalize_pair_embedding = bool(getattr(config, "normalize_pair_embedding", False))

        self.dropout = nn.Dropout(float(getattr(config, "dropout", 0.1)))
        self.pair_projection = nn.Sequential(
            nn.Linear(hidden_size, scoring_dim),
            nn.GELU(),
            nn.LayerNorm(scoring_dim),
        )

        if self.is_open_set or self.is_hybrid:
            relation_label_ids = [
                int(label_id)
                for label, label_id in sorted(self.label_to_id.items(), key=lambda kv: int(kv[1]))
                if int(label_id) != int(self.no_link_id)
            ]
            if not relation_label_ids:
                raise ValueError("Open-set / hybrid mode requires at least one positive relation label.")
            self.num_relation_labels = len(relation_label_ids)
            self.register_buffer("relation_label_ids", torch.tensor(relation_label_ids, dtype=torch.long), persistent=False)
            label_to_relation_index = torch.full((self.num_labels,), -100, dtype=torch.long)
            for rel_idx, label_id in enumerate(relation_label_ids):
                label_to_relation_index[label_id] = rel_idx
            self.register_buffer("label_id_to_relation_index", label_to_relation_index, persistent=False)

            self.label_embeddings = nn.Parameter(torch.empty(self.num_relation_labels, scoring_dim))
            self.label_bias = nn.Parameter(torch.zeros(self.num_relation_labels))
            score_scale = float(getattr(config, "open_set_score_scale", 16.0))
            self.open_set_learnable_scale = bool(getattr(config, "open_set_learnable_scale", True))
            if self.open_set_learnable_scale:
                self.log_score_scale = nn.Parameter(torch.tensor(math.log(max(score_scale, 1e-6)), dtype=torch.float))
            else:
                self.register_buffer("fixed_score_scale", torch.tensor(score_scale, dtype=torch.float), persistent=False)
            self.open_set_known_weight = float(getattr(config, "open_set_known_weight", 1.0))
            self.open_set_known_margin = float(getattr(config, "open_set_known_margin", 1.0))
            self.open_set_unknown_weight = float(getattr(config, "open_set_unknown_weight", 0.25))
            self.open_set_unknown_margin = float(getattr(config, "open_set_unknown_margin", -1.0))
            self.open_set_inference_threshold = float(getattr(config, "open_set_inference_threshold", 0.0))
            self._open_set_last_parts: dict[str, torch.Tensor] = {}
            if relation_class_weight is not None and len(relation_class_weight) > 0:
                if int(relation_class_weight.numel()) != self.num_relation_labels:
                    raise ValueError(
                        f"relation_class_weight length {relation_class_weight.numel()} != num_relation_labels {self.num_relation_labels}"
                    )
                self.register_buffer("relation_class_weight", relation_class_weight.float())
            else:
                self.relation_class_weight = None
        else:
            self.num_relation_labels = self.num_labels - 1
            self.label_embeddings = nn.Parameter(torch.empty(self.num_labels, scoring_dim))
            self.label_bias = nn.Parameter(torch.zeros(self.num_labels))
            self.relation_class_weight = None

        nn.init.normal_(self.label_embeddings, mean=0.0, std=0.02)

        if self.is_hybrid:
            self.hybrid_margin = float(getattr(config, "hybrid_arcface_margin", 0.2))
            hyb_scale = float(getattr(config, "hybrid_arcface_scale", 20.0))
            self.hybrid_learnable_scale = bool(getattr(config, "hybrid_learnable_scale", False))
            if self.hybrid_learnable_scale:
                self.hybrid_log_scale = nn.Parameter(torch.tensor(math.log(max(hyb_scale, 1e-6)), dtype=torch.float))
            else:
                self.register_buffer("hybrid_fixed_scale", torch.tensor(hyb_scale, dtype=torch.float), persistent=False)
            self.hybrid_relation_ce_weight = float(getattr(config, "hybrid_relation_ce_weight", 1.0))
            self.hybrid_gate_weight = float(getattr(config, "hybrid_gate_weight", 1.0))
            self.hybrid_contrastive_weight = float(getattr(config, "hybrid_contrastive_weight", 0.0))
            self.hybrid_contrastive_temperature = float(getattr(config, "hybrid_contrastive_temperature", 0.1))
            self.hybrid_gate_threshold = float(getattr(config, "hybrid_gate_threshold", 0.5))
            self.hybrid_gate_pos_weight = float(getattr(config, "hybrid_gate_pos_weight", 1.0))
            self.hybrid_ood_mode = str(getattr(config, "hybrid_ood_mode", "none")).lower()
            self.hybrid_ood_weight = float(getattr(config, "hybrid_ood_weight", 0.0))
            self.hybrid_ood_margin = float(getattr(config, "hybrid_ood_margin", 0.1))
            self.hybrid_group_margin_weight = float(getattr(config, "hybrid_group_margin_weight", 0.0))
            self.hybrid_group_use_arcface = bool(getattr(config, "hybrid_group_use_arcface", True))
            self.hybrid_proto_sep_weight = float(getattr(config, "hybrid_proto_sep_weight", 0.0))
            self.hybrid_proto_sep_margin = float(getattr(config, "hybrid_proto_sep_margin", 0.0))
            self.hybrid_logit_adjust_tau = float(getattr(config, "hybrid_logit_adjust_tau", 0.0))
            self.hybrid_margin_warmup_epochs = float(getattr(config, "hybrid_margin_warmup_epochs", 0.0))
            self.hybrid_current_margin = 0.0 if self.hybrid_margin_warmup_epochs > 0.0 else self.hybrid_margin
            self.hybrid_supcon_include_nolink = bool(getattr(config, "hybrid_supcon_include_nolink", True))
            self.hybrid_unknown_sep_weight = float(getattr(config, "hybrid_unknown_sep_weight", 0.0))
            self.hybrid_unknown_sep_margin = float(getattr(config, "hybrid_unknown_sep_margin", 0.4))
            if relation_log_prior is not None and int(relation_log_prior.numel()) == self.num_relation_labels:
                self.register_buffer("relation_log_prior", relation_log_prior.float(), persistent=False)
            else:
                self.relation_log_prior = None
            self.hybrid_graph_context_weight = float(getattr(config, "hybrid_graph_context_weight", 0.0))
            if self.hybrid_graph_context_weight > 0.0:
                gc_hidden = int(getattr(config, "hybrid_graph_context_hidden", 64))
                self.graph_prior_mlp = nn.Sequential(
                    nn.Linear(2 * self.num_relation_labels, gc_hidden), nn.GELU(),
                    nn.Linear(gc_hidden, self.num_relation_labels),
                )
            else:
                self.graph_prior_mlp = None
            id_to_label_local = {int(v): k for k, v in self.label_to_id.items()}
            name_to_col = {id_to_label_local[int(rid)]: i for i, rid in enumerate(relation_label_ids)}
            self.relation_groups: list[torch.Tensor] = []
            groups_str = str(getattr(config, "hybrid_relation_groups", "") or "")
            for grp in groups_str.split("|"):
                cols = [name_to_col[n.strip()] for n in grp.split(",") if n.strip() in name_to_col]
                if len(cols) >= 2:
                    self.relation_groups.append(torch.tensor(sorted(set(cols)), dtype=torch.long))
            gate_hidden = int(getattr(config, "hybrid_gate_hidden", 0))
            if gate_hidden > 0:
                self.link_gate = nn.Sequential(
                    nn.Linear(scoring_dim, gate_hidden), nn.GELU(), nn.Linear(gate_hidden, 1)
                )
            else:
                self.link_gate = nn.Linear(scoring_dim, 1)
            self._hybrid_last_parts: dict[str, torch.Tensor] = {}

        if pos_weight is not None:
            self.register_buffer("pos_weight", pos_weight.float())
        else:
            self.pos_weight = None

        self.val_acc = MulticlassAccuracy(num_classes=self.num_labels, average="micro")
        self.val_macro_f1 = MulticlassF1Score(num_classes=self.num_labels, average="macro")
        self.val_positive_macro_f1 = MulticlassF1Score(num_classes=self.num_labels, average="macro", ignore_index=self.no_link_id)
        self.val_link_acc = BinaryAccuracy()
        self.val_link_f1 = BinaryF1Score()

        self.test_acc = MulticlassAccuracy(num_classes=self.num_labels, average="micro")
        self.test_macro_f1 = MulticlassF1Score(num_classes=self.num_labels, average="macro")
        self.test_positive_macro_f1 = MulticlassF1Score(num_classes=self.num_labels, average="macro", ignore_index=self.no_link_id)
        self.test_link_acc = BinaryAccuracy()
        self.test_link_f1 = BinaryF1Score()

    @staticmethod
    def _harmonic_mean(a: torch.Tensor, b: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
        return 2.0 * a * b / (a + b + eps)

    def _pool(self, last_hidden_state: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        if self.pooling == "mean":
            mask = attention_mask.unsqueeze(-1).float()
            summed = (last_hidden_state * mask).sum(dim=1)
            denom = mask.sum(dim=1).clamp(min=1e-9)
            return summed / denom
        return last_hidden_state[:, 0]

    def _encode_pair(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        pooled = self._pool(outputs.last_hidden_state, attention_mask)
        return self.pair_projection(self.dropout(pooled))

    def _open_set_scale(self) -> torch.Tensor:
        if getattr(self, "open_set_learnable_scale", False):
            return self.log_score_scale.exp().clamp(1.0, 100.0)
        return self.fixed_score_scale.to(device=self.label_embeddings.device, dtype=self.label_embeddings.dtype)

    def _open_set_relation_logits(self, z: torch.Tensor) -> torch.Tensor:
        z = F.normalize(z, p=2, dim=-1)
        label_emb = F.normalize(self.label_embeddings, p=2, dim=-1)
        return self._open_set_scale() * (z @ label_emb.t()) + self.label_bias

    def _closed_set_logits(self, z: torch.Tensor) -> torch.Tensor:
        if self.normalize_pair_embedding:
            z = F.normalize(z, p=2, dim=-1)
            label_emb = F.normalize(self.label_embeddings, p=2, dim=-1)
        else:
            label_emb = self.label_embeddings
        return z @ label_emb.t() / math.sqrt(label_emb.shape[-1]) + self.label_bias

    def _relation_to_full_logits(self, relation_logits: torch.Tensor) -> torch.Tensor:
        full_logits = torch.full(
            (relation_logits.size(0), self.num_labels),
            fill_value=float(self.open_set_inference_threshold),
            dtype=relation_logits.dtype,
            device=relation_logits.device,
        )
        relation_label_ids = self.relation_label_ids.to(device=relation_logits.device)
        full_logits.index_copy_(1, relation_label_ids, relation_logits)
        return full_logits

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor,
                graph_profile: torch.Tensor | None = None) -> torch.Tensor:
        z = self._encode_pair(input_ids, attention_mask)
        if self.is_hybrid:
            out = self._hybrid_outputs_from_z(z, graph_profile)
            return out["full_logits"]
        if self.is_open_set:
            relation_logits = self._open_set_relation_logits(z)
            return self._relation_to_full_logits(relation_logits)
        return self._closed_set_logits(z)

    def _hybrid_scale(self) -> torch.Tensor:
        if getattr(self, "hybrid_learnable_scale", False):
            return self.hybrid_log_scale.exp().clamp(1.0, 100.0)
        return self.hybrid_fixed_scale.to(device=self.label_embeddings.device, dtype=self.label_embeddings.dtype)

    def _hybrid_cosine(self, z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z_norm = F.normalize(z, p=2, dim=-1)
        proto = F.normalize(self.label_embeddings, p=2, dim=-1)
        cos = z_norm @ proto.t()
        return z_norm, cos

    def _arcface_logits(self, cos: torch.Tensor, relation_targets: torch.Tensor) -> torch.Tensor:
        scale = self._hybrid_scale()
        m = float(getattr(self, "hybrid_current_margin", self.hybrid_margin))
        if m <= 0.0:
            return scale * cos
        eps = 1e-6
        cos_c = cos.clamp(-1.0 + eps, 1.0 - eps)
        theta = torch.acos(cos_c)
        target_cos = torch.cos(theta + m)
        one_hot = torch.zeros_like(cos)
        one_hot.scatter_(1, relation_targets.long().unsqueeze(1), 1.0)
        margin_cos = one_hot * target_cos + (1.0 - one_hot) * cos
        return scale * margin_cos

    def _hybrid_full_logits(self, relation_scores: torch.Tensor, gate_logit: torch.Tensor) -> torch.Tensor:
        thr = min(max(float(self.hybrid_gate_threshold), 1e-6), 1.0 - 1e-6)
        gate_thr_logit = math.log(thr / (1.0 - thr))
        max_rel = relation_scores.max(dim=-1, keepdim=True).values
        no_link_logit = max_rel.squeeze(-1) + (gate_thr_logit - gate_logit)
        full = torch.empty(
            (relation_scores.size(0), self.num_labels),
            dtype=relation_scores.dtype, device=relation_scores.device,
        )
        rel_ids = self.relation_label_ids.to(device=relation_scores.device)
        full.index_copy_(1, rel_ids, relation_scores)
        full[:, self.no_link_id] = no_link_logit
        return full

    def _graph_prior(self, graph_profile: torch.Tensor | None) -> torch.Tensor | None:
        if self.graph_prior_mlp is None or graph_profile is None:
            return None
        prior = self.graph_prior_mlp(graph_profile)
        has_ctx = (graph_profile.abs().sum(dim=-1, keepdim=True) > 0).float()
        return prior * has_ctx

    def _hybrid_outputs_from_z(self, z: torch.Tensor, graph_profile: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
        z_norm, cos = self._hybrid_cosine(z)
        relation_scores = self._hybrid_scale() * cos
        prior = self._graph_prior(graph_profile)
        if prior is not None:
            relation_scores = relation_scores + self.hybrid_graph_context_weight * prior
        gate_logit = self.link_gate(z).squeeze(-1)
        full_logits = self._hybrid_full_logits(relation_scores, gate_logit)
        return {
            "z_norm": z_norm,
            "cos": cos,
            "relation_scores": relation_scores,
            "gate_logit": gate_logit,
            "full_logits": full_logits,
            "graph_prior": prior,
        }

    @torch.no_grad()
    def score_batch(self, input_ids: torch.Tensor, attention_mask: torch.Tensor,
                    graph_profile: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
        """Public helper for evaluation. Returns relation scores, gate logit/prob, full logits.

        For hybrid mode. relation_scores columns are ordered as self.relation_label_ids.
        """
        z = self._encode_pair(input_ids, attention_mask)
        out = self._hybrid_outputs_from_z(z, graph_profile)
        out["gate_prob"] = torch.sigmoid(out["gate_logit"])
        return out

    def _smooth_targets(self, target: torch.Tensor) -> torch.Tensor:
        eps = self.label_smoothing
        if eps <= 0:
            return target
        k = target.size(1)
        return target * (1.0 - eps) + (1.0 - target) * (eps / max(k - 1, 1))

    def _extract_relation_logits(self, full_logits: torch.Tensor) -> torch.Tensor:
        return full_logits.index_select(1, self.relation_label_ids.to(device=full_logits.device))

    def _open_set_loss(self, full_logits: torch.Tensor, label_id: torch.Tensor) -> torch.Tensor:
        relation_logits = self._extract_relation_logits(full_logits)
        known_mask = label_id != self.no_link_id
        unknown_mask = ~known_mask
        losses: list[torch.Tensor] = []
        parts: dict[str, torch.Tensor] = {}

        if known_mask.any():
            relation_targets = self.label_id_to_relation_index.to(device=label_id.device)[label_id[known_mask]]
            if (relation_targets < 0).any():
                bad = label_id[known_mask][relation_targets < 0].detach().cpu().tolist()
                raise ValueError(f"Found positive label ids that are not relation labels in open-set mode: {bad[:10]}")
            weight = self.relation_class_weight
            if weight is not None:
                weight = weight.to(device=relation_logits.device, dtype=relation_logits.dtype)
            known_logits = relation_logits[known_mask]
            pos_ce = F.cross_entropy(
                known_logits,
                relation_targets.long(),
                weight=weight,
                label_smoothing=self.label_smoothing,
            )
            true_scores = known_logits.gather(1, relation_targets.long().unsqueeze(1)).squeeze(1)
            known_accept = F.relu(float(self.open_set_known_margin) - true_scores).pow(2).mean()
            losses.append(pos_ce + float(self.open_set_known_weight) * known_accept)
            parts["pos_ce"] = pos_ce.detach()
            parts["known_accept"] = known_accept.detach()
            parts["known_true_score_mean"] = true_scores.detach().mean()

        if unknown_mask.any():
            max_relation_score = relation_logits[unknown_mask].max(dim=-1).values
            unknown_reject = F.relu(max_relation_score - float(self.open_set_unknown_margin)).pow(2).mean()
            losses.append(float(self.open_set_unknown_weight) * unknown_reject)
            parts["unknown_reject"] = unknown_reject.detach()
            parts["unknown_max_score_mean"] = max_relation_score.detach().mean()

        if getattr(self, "open_set_learnable_scale", False):
            parts["score_scale"] = self._open_set_scale().detach()

        self._open_set_last_parts = parts
        if not losses:
            return relation_logits.sum() * 0.0
        return sum(losses)

    def _supcon_loss(self, z_norm: torch.Tensor, sup_labels: torch.Tensor) -> torch.Tensor:
        device = z_norm.device
        sim = (z_norm @ z_norm.t()) / max(self.hybrid_contrastive_temperature, 1e-6)
        n = sim.size(0)
        self_mask = torch.eye(n, dtype=torch.bool, device=device)
        sim = sim.masked_fill(self_mask, float("-inf"))
        same = sup_labels.unsqueeze(0) == sup_labels.unsqueeze(1)
        same = same & ~self_mask
        log_prob = sim - torch.logsumexp(sim, dim=1, keepdim=True)
        pos_counts = same.sum(dim=1)
        valid = pos_counts > 0
        if not valid.any():
            return z_norm.sum() * 0.0
        pos_log_prob = log_prob.masked_fill(~same, 0.0).sum(dim=1)
        mean_log_prob_pos = pos_log_prob[valid] / pos_counts[valid].clamp(min=1)
        return -mean_log_prob_pos.mean()

    def _hybrid_loss(self, out: dict[str, torch.Tensor], label_id: torch.Tensor) -> torch.Tensor:
        label_id = label_id.long()
        known_mask = label_id != self.no_link_id
        link_target = known_mask.float()
        parts: dict[str, torch.Tensor] = {}
        total = out["full_logits"].sum() * 0.0

        if known_mask.any():
            rel_idx = self.label_id_to_relation_index.to(device=label_id.device)[label_id[known_mask]]
            if (rel_idx < 0).any():
                bad = label_id[known_mask][rel_idx < 0].detach().cpu().tolist()
                raise ValueError(f"Hybrid: positive label ids not in relation set: {bad[:10]}")
            cos_known = out["cos"][known_mask]
            arc_logits = self._arcface_logits(cos_known, rel_idx)
            if out.get("graph_prior") is not None:
                arc_logits = arc_logits + self.hybrid_graph_context_weight * out["graph_prior"][known_mask]
            if self.hybrid_logit_adjust_tau > 0.0 and getattr(self, "relation_log_prior", None) is not None:
                arc_logits = arc_logits + self.hybrid_logit_adjust_tau * self.relation_log_prior.to(arc_logits.device)
            weight = self.relation_class_weight
            if weight is not None:
                weight = weight.to(device=arc_logits.device, dtype=arc_logits.dtype)
            rel_ce = F.cross_entropy(arc_logits, rel_idx.long(), weight=weight, label_smoothing=self.label_smoothing)
            total = total + self.hybrid_relation_ce_weight * rel_ce
            parts["rel_ce"] = rel_ce.detach()
            with torch.no_grad():
                true_cos = cos_known.gather(1, rel_idx.long().unsqueeze(1)).squeeze(1)
                parts["true_cos_mean"] = true_cos.mean()

            if self.hybrid_group_margin_weight > 0.0 and self.relation_groups:
                scale = self._hybrid_scale()
                group_loss = cos_known.sum() * 0.0
                n_used = 0
                for g in self.relation_groups:
                    g = g.to(cos_known.device)
                    in_g = (rel_idx.unsqueeze(1) == g.unsqueeze(0)).any(dim=1)
                    if int(in_g.sum()) == 0:
                        continue
                    sub_cos = cos_known[in_g][:, g]
                    tgt_global = rel_idx[in_g]
                    local_tgt = (g.unsqueeze(0) == tgt_global.unsqueeze(1)).float().argmax(dim=1)
                    if self.hybrid_group_use_arcface and self.hybrid_margin > 0.0:
                        sub_logits = self._arcface_logits(sub_cos, local_tgt)
                    else:
                        sub_logits = scale * sub_cos
                    group_loss = group_loss + F.cross_entropy(sub_logits, local_tgt.long())
                    n_used += 1
                if n_used > 0:
                    group_loss = group_loss / n_used
                    total = total + self.hybrid_group_margin_weight * group_loss
                    parts["group_ce"] = group_loss.detach()

        if self.hybrid_proto_sep_weight > 0.0 and self.relation_groups:
            P = F.normalize(self.label_embeddings, p=2, dim=-1)
            sep = P.sum() * 0.0
            n_used = 0
            for g in self.relation_groups:
                g = g.to(P.device)
                Pg = P[g]
                S = Pg @ Pg.t()
                m = ~torch.eye(len(g), dtype=torch.bool, device=P.device)
                pen = F.relu(S[m].abs() - self.hybrid_proto_sep_margin)
                sep = sep + pen.pow(2).mean()
                n_used += 1
            if n_used > 0:
                sep = sep / n_used
                total = total + self.hybrid_proto_sep_weight * sep
                parts["proto_sep"] = sep.detach()

        pw = torch.tensor(self.hybrid_gate_pos_weight, device=label_id.device, dtype=out["gate_logit"].dtype)
        gate_bce = F.binary_cross_entropy_with_logits(out["gate_logit"], link_target, pos_weight=pw)
        total = total + self.hybrid_gate_weight * gate_bce
        parts["gate_bce"] = gate_bce.detach()
        with torch.no_grad():
            gate_pred = (torch.sigmoid(out["gate_logit"]) >= self.hybrid_gate_threshold).float()
            parts["gate_acc"] = (gate_pred == link_target).float().mean()

        unknown_mask = ~known_mask
        if self.hybrid_ood_weight > 0.0 and self.hybrid_ood_mode != "none" and unknown_mask.any():
            cos_unk = out["cos"][unknown_mask]
            if self.hybrid_ood_mode == "entropy":
                logp = F.log_softmax(self._hybrid_scale() * cos_unk, dim=1)
                ood = -logp.mean()
            elif self.hybrid_ood_mode == "margin":
                ood = F.relu(cos_unk.max(dim=1).values - self.hybrid_ood_margin).pow(2).mean()
            else:
                raise ValueError(f"Unknown hybrid_ood_mode: {self.hybrid_ood_mode}")
            total = total + self.hybrid_ood_weight * ood
            parts["ood"] = ood.detach()
            with torch.no_grad():
                parts["ood_unk_maxcos"] = cos_unk.max(dim=1).values.mean()

        if self.hybrid_unknown_sep_weight > 0.0 and unknown_mask.any() and known_mask.any():
            sim_uk = out["z_norm"][unknown_mask] @ out["z_norm"][known_mask].detach().t()
            unk_sep = F.relu(sim_uk - self.hybrid_unknown_sep_margin).mean()
            total = total + self.hybrid_unknown_sep_weight * unk_sep
            parts["unk_sep"] = unk_sep.detach()
            with torch.no_grad():
                parts["unk_sep_maxsim"] = sim_uk.max(dim=1).values.mean() if sim_uk.numel() else sim_uk.sum()

        if self.hybrid_contrastive_weight > 0.0:
            if self.hybrid_supcon_include_nolink:
                sup_labels = self.label_id_to_relation_index.to(device=label_id.device)[label_id].clone()
                sup_labels[~known_mask] = self.num_relation_labels
                supcon = self._supcon_loss(out["z_norm"], sup_labels)
            elif known_mask.any():
                sup_labels = self.label_id_to_relation_index.to(device=label_id.device)[label_id[known_mask]]
                supcon = self._supcon_loss(out["z_norm"][known_mask], sup_labels)
            else:
                supcon = out["z_norm"].sum() * 0.0
            total = total + self.hybrid_contrastive_weight * supcon
            parts["supcon"] = supcon.detach()

        if getattr(self, "hybrid_learnable_scale", False):
            parts["scale"] = self._hybrid_scale().detach()
        self._hybrid_last_parts = parts
        return total

    def _loss(self, logits: torch.Tensor, target: torch.Tensor, label_id: torch.Tensor) -> torch.Tensor:
        if self.is_open_set:
            return self._open_set_loss(logits, label_id.long())
        if self.loss_type == "ce":
            return F.cross_entropy(logits, label_id, label_smoothing=self.label_smoothing)
        target = self._smooth_targets(target)
        return F.binary_cross_entropy_with_logits(logits, target, pos_weight=self.pos_weight)

    def _shared_step(self, batch: dict[str, torch.Tensor], stage: str):
        label_id = batch["label_id"].long()
        target = batch["target"].float()

        if self.is_hybrid:
            z = self._encode_pair(batch["input_ids"], batch["attention_mask"])
            out = self._hybrid_outputs_from_z(z, batch.get("graph_profile"))
            logits = out["full_logits"]
            loss = self._hybrid_loss(out, label_id)
        else:
            logits = self(batch["input_ids"], batch["attention_mask"])
            loss = self._loss(logits, target, label_id)

        pred = logits.argmax(dim=-1)
        link_pred = (pred != self.no_link_id).int()
        link_true = (label_id != self.no_link_id).int()

        self.log(f"{stage}/loss", loss, prog_bar=(stage == "train"), on_step=(stage == "train"), on_epoch=True)
        if self.is_open_set:
            for name, value in getattr(self, "_open_set_last_parts", {}).items():
                self.log(
                    f"{stage}/open_set_{name}",
                    value,
                    prog_bar=(stage == "train" and name in {"known_accept", "unknown_reject"}),
                    on_step=(stage == "train"),
                    on_epoch=True,
                )
        if self.is_hybrid:
            for name, value in getattr(self, "_hybrid_last_parts", {}).items():
                self.log(
                    f"{stage}/hybrid_{name}",
                    value,
                    prog_bar=(stage == "train" and name in {"rel_ce", "gate_bce", "gate_acc"}),
                    on_step=(stage == "train"),
                    on_epoch=True,
                )
        return loss, pred, label_id, link_pred, link_true

    def on_train_epoch_start(self):
        if self.is_hybrid and self.hybrid_margin_warmup_epochs > 0.0:
            frac = min(1.0, float(self.current_epoch) / max(self.hybrid_margin_warmup_epochs, 1e-6))
            self.hybrid_current_margin = float(self.hybrid_margin) * frac
            self.log("train/arcface_margin", self.hybrid_current_margin, on_step=False, on_epoch=True)

    def training_step(self, batch, batch_idx):
        loss, pred, label_id, link_pred, link_true = self._shared_step(batch, "train")
        if batch_idx % 20 == 0:
            acc = (pred == label_id).float().mean()
            self.log("train/acc_step", acc, prog_bar=True)
        return loss

    def validation_step(self, batch, batch_idx):
        loss, pred, label_id, link_pred, link_true = self._shared_step(batch, "val")
        self.val_acc.update(pred, label_id)
        self.val_macro_f1.update(pred, label_id)
        self.val_positive_macro_f1.update(pred, label_id)
        self.val_link_acc.update(link_pred, link_true)
        self.val_link_f1.update(link_pred, link_true)

    def on_validation_epoch_end(self):
        acc = self.val_acc.compute()
        macro_f1 = self.val_macro_f1.compute()
        pos_macro_f1 = self.val_positive_macro_f1.compute()
        link_acc = self.val_link_acc.compute()
        link_f1 = self.val_link_f1.compute()
        kgc_macro_f1 = self._harmonic_mean(pos_macro_f1, link_f1)
        self.log("val/acc", acc, prog_bar=True)
        self.log("val/macro_f1", macro_f1, prog_bar=True)
        self.log("val/positive_macro_f1", pos_macro_f1, prog_bar=True)
        self.log("val/link_acc", link_acc, prog_bar=False)
        self.log("val/link_f1", link_f1, prog_bar=True)
        self.log("val/kgc_macro_f1", kgc_macro_f1, prog_bar=True)
        self.val_acc.reset(); self.val_macro_f1.reset(); self.val_positive_macro_f1.reset(); self.val_link_acc.reset(); self.val_link_f1.reset()

    def test_step(self, batch, batch_idx):
        loss, pred, label_id, link_pred, link_true = self._shared_step(batch, "test")
        self.test_acc.update(pred, label_id)
        self.test_macro_f1.update(pred, label_id)
        self.test_positive_macro_f1.update(pred, label_id)
        self.test_link_acc.update(link_pred, link_true)
        self.test_link_f1.update(link_pred, link_true)

    def on_test_epoch_end(self):
        acc = self.test_acc.compute()
        macro_f1 = self.test_macro_f1.compute()
        pos_macro_f1 = self.test_positive_macro_f1.compute()
        link_acc = self.test_link_acc.compute()
        link_f1 = self.test_link_f1.compute()
        kgc_macro_f1 = self._harmonic_mean(pos_macro_f1, link_f1)
        self.log("test/acc", acc)
        self.log("test/macro_f1", macro_f1)
        self.log("test/positive_macro_f1", pos_macro_f1)
        self.log("test/link_acc", link_acc)
        self.log("test/link_f1", link_f1)
        self.log("test/kgc_macro_f1", kgc_macro_f1)
        self.test_acc.reset(); self.test_macro_f1.reset(); self.test_positive_macro_f1.reset(); self.test_link_acc.reset(); self.test_link_f1.reset()

    def configure_optimizers(self):
        encoder_lr = float(getattr(self.config_obj, "learning_rate", 2e-5))
        head_lr = float(getattr(self.config_obj, "head_learning_rate", encoder_lr * 5.0))
        weight_decay = float(getattr(self.config_obj, "weight_decay", 0.01))
        no_decay = ["bias", "LayerNorm.weight", "layer_norm.weight", "norm.weight"]

        encoder_decay, encoder_no_decay = [], []
        for name, param in self.encoder.named_parameters():
            if not param.requires_grad:
                continue
            if any(nd in name for nd in no_decay):
                encoder_no_decay.append(param)
            else:
                encoder_decay.append(param)

        encoder_param_ids = {id(p) for p in self.encoder.parameters()}
        head_params = [
            p for p in self.parameters()
            if p.requires_grad and id(p) not in encoder_param_ids
        ]

        optimizer_grouped_parameters = [
            {"params": encoder_decay, "weight_decay": weight_decay, "lr": encoder_lr},
            {"params": encoder_no_decay, "weight_decay": 0.0, "lr": encoder_lr},
            {"params": head_params, "weight_decay": weight_decay, "lr": head_lr},
        ]
        optimizer = AdamW(optimizer_grouped_parameters)

        trainer = getattr(self, "trainer", None)
        if trainer is None or trainer.estimated_stepping_batches is None:
            return optimizer
        total_steps = int(trainer.estimated_stepping_batches)
        warmup_steps = int(total_steps * float(getattr(self.config_obj, "warmup_ratio", 0.06)))
        scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps)
        return {
            "optimizer": optimizer,
            "lr_scheduler": {"scheduler": scheduler, "interval": "step", "frequency": 1},
        }

