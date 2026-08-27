"""Minimal reference modules for IDDA-MoE.

The module accepts hidden states from a frozen language-model backbone. It
implements the paper's metadata-conditioned dense routing, expert-wise IA-CA,
attention pooling, four aspect heads, and dense-routing balancing loss. It does
not include the proprietary data pipeline or the production training loop.
"""

from __future__ import annotations

import math
from typing import Dict, Optional

import torch
from torch import Tensor, nn


EXPERT_NAMES = ("stance", "uncertainty", "credibility", "novelty")
SECTION_TYPES = {
    "prepared_remarks": 0,
    "analyst_questions": 1,
    "management_answers": 2,
}
SPEAKER_ROLES = {"management": 0, "analyst": 1}


def _token_metadata(ids: Tensor, token_states: Tensor) -> Tensor:
    """Expand [batch] metadata IDs to [batch, tokens] when needed."""
    if ids.ndim == 1:
        ids = ids[:, None].expand(-1, token_states.size(1))
    if ids.shape != token_states.shape[:2]:
        raise ValueError("Metadata IDs must have shape [batch] or [batch, tokens].")
    return ids


class MetadataConditionedRouter(nn.Module):
    """Dense router conditioned on token, section, and speaker representations."""

    def __init__(
        self,
        hidden_size: int,
        metadata_size: int = 32,
        num_experts: int = 4,
    ) -> None:
        super().__init__()
        self.section_embedding = nn.Embedding(len(SECTION_TYPES), metadata_size)
        self.role_embedding = nn.Embedding(len(SPEAKER_ROLES), metadata_size)
        self.gate = nn.Linear(hidden_size + 2 * metadata_size, num_experts)

    def forward(
        self,
        token_states: Tensor,
        section_ids: Tensor,
        role_ids: Tensor,
    ) -> Tensor:
        section_ids = _token_metadata(section_ids, token_states)
        role_ids = _token_metadata(role_ids, token_states)
        router_input = torch.cat(
            (
                token_states,
                self.section_embedding(section_ids),
                self.role_embedding(role_ids),
            ),
            dim=-1,
        )
        return torch.softmax(self.gate(router_input), dim=-1)


class IDDAMoELayer(nn.Module):
    """Dense LoRA experts with expert-wise Interaction-Aware Cross-Attention."""

    def __init__(
        self,
        hidden_size: int,
        rank: int = 16,
        alpha: float = 32.0,
        dropout: float = 0.1,
        metadata_size: int = 32,
        gamma_init: float = 1.0,
    ) -> None:
        super().__init__()
        self.rank = rank
        self.scaling = alpha / rank
        self.num_experts = len(EXPERT_NAMES)

        self.router = MetadataConditionedRouter(
            hidden_size=hidden_size,
            metadata_size=metadata_size,
            num_experts=self.num_experts,
        )
        self.down_projections = nn.ModuleList(
            nn.Linear(hidden_size, rank, bias=False) for _ in EXPERT_NAMES
        )
        self.up_projections = nn.ModuleList(
            nn.Linear(rank, hidden_size, bias=False) for _ in EXPERT_NAMES
        )
        self.key_projection = nn.Linear(hidden_size, rank, bias=False)
        self.value_projection = nn.Linear(hidden_size, rank, bias=False)
        self.gamma = nn.Parameter(torch.tensor(float(gamma_init)))
        self.dropout = nn.Dropout(dropout)

    def _interaction_context(
        self,
        query: Tensor,
        reference_states: Optional[Tensor],
        reference_mask: Optional[Tensor],
    ) -> Tensor:
        if reference_states is None or reference_states.size(1) == 0:
            return torch.zeros_like(query)

        keys = self.key_projection(reference_states)
        values = self.value_projection(reference_states)
        attention_logits = torch.matmul(query, keys.transpose(-1, -2))
        attention_logits = attention_logits / math.sqrt(self.rank)

        if reference_mask is not None:
            if reference_mask.shape != reference_states.shape[:2]:
                raise ValueError("reference_mask must have shape [batch, reference_tokens].")
            if not torch.all(reference_mask.any(dim=1)):
                raise ValueError("Each supplied reference must contain at least one valid token.")
            attention_logits = attention_logits.masked_fill(
                ~reference_mask[:, None, :], torch.finfo(attention_logits.dtype).min
            )

        attention = torch.softmax(attention_logits, dim=-1)
        return torch.matmul(attention, values)

    def forward(
        self,
        token_states: Tensor,
        base_output: Tensor,
        section_ids: Tensor,
        role_ids: Tensor,
        reference_states: Optional[Tensor] = None,
        reference_mask: Optional[Tensor] = None,
    ) -> Dict[str, Tensor]:
        """Apply the IDDA-MoE residual update.

        `token_states` represents x_curr and `base_output` represents W_0 x_curr
        in the paper. When no reference is supplied, IA-CA contributes zero and
        the update reduces to the DA-MoE forward pass.
        """
        if token_states.shape != base_output.shape:
            raise ValueError("token_states and base_output must have the same shape.")

        routing_weights = self.router(token_states, section_ids, role_ids)
        routed_update = torch.zeros_like(base_output)
        lora_input = self.dropout(token_states)

        for expert_index, (down, up) in enumerate(
            zip(self.down_projections, self.up_projections)
        ):
            query = down(lora_input)
            context = self._interaction_context(
                query=query,
                reference_states=reference_states,
                reference_mask=reference_mask,
            )
            expert_update = up(query + self.gamma * context)
            routed_update = routed_update + (
                routing_weights[..., expert_index : expert_index + 1] * expert_update
            )

        hidden_states = base_output + self.scaling * routed_update
        return {
            "hidden_states": hidden_states,
            "routing_weights": routing_weights,
        }


class AttentionSequencePooling(nn.Module):
    """Attention pooling from token representations to one section representation."""

    def __init__(self, hidden_size: int, pooling_size: Optional[int] = None) -> None:
        super().__init__()
        pooling_size = pooling_size or hidden_size
        self.projection = nn.Linear(hidden_size, pooling_size)
        self.score = nn.Linear(pooling_size, 1, bias=False)

    def forward(self, hidden_states: Tensor, token_mask: Optional[Tensor] = None) -> Dict[str, Tensor]:
        logits = self.score(torch.tanh(self.projection(hidden_states))).squeeze(-1)
        if token_mask is not None:
            if token_mask.shape != hidden_states.shape[:2]:
                raise ValueError("token_mask must have shape [batch, tokens].")
            logits = logits.masked_fill(~token_mask, torch.finfo(logits.dtype).min)
        weights = torch.softmax(logits, dim=-1)
        pooled = torch.sum(weights.unsqueeze(-1) * hidden_states, dim=1)
        return {"section_hidden": pooled, "pooling_weights": weights}


class AspectHeads(nn.Module):
    """Four projections with the ranges used by the Micro-Level targets."""

    def __init__(self, hidden_size: int) -> None:
        super().__init__()
        self.stance = nn.Linear(hidden_size, 1)
        self.uncertainty = nn.Linear(hidden_size, 1)
        self.credibility = nn.Linear(hidden_size, 1)
        self.novelty = nn.Linear(hidden_size, 1)

    def forward(self, section_hidden: Tensor) -> Tensor:
        return torch.cat(
            (
                2.0 * torch.tanh(self.stance(section_hidden)),
                torch.sigmoid(self.uncertainty(section_hidden)),
                torch.sigmoid(self.credibility(section_hidden)),
                torch.sigmoid(self.novelty(section_hidden)),
            ),
            dim=-1,
        )


def dense_routing_balance_loss(
    routing_weights: Tensor,
    token_mask: Optional[Tensor] = None,
) -> Tensor:
    """Compute L_bal = K * sum_k P_k^2 for dense routing."""
    if token_mask is None:
        mean_mass = routing_weights.mean(dim=(0, 1))
    else:
        valid = token_mask.to(routing_weights.dtype).unsqueeze(-1)
        mean_mass = (routing_weights * valid).sum(dim=(0, 1)) / valid.sum().clamp_min(1.0)
    return routing_weights.size(-1) * mean_mass.square().sum()


def joint_training_loss(
    predicted_aspects: Tensor,
    target_aspects: Tensor,
    routing_weights: Tensor,
    token_mask: Optional[Tensor] = None,
    balance_coefficient: float = 0.01,
) -> Dict[str, Tensor]:
    """Combine four-target MSE with the dense-routing balancing term."""
    if predicted_aspects.shape != target_aspects.shape:
        raise ValueError("Predicted and target aspect tensors must have the same shape.")
    if predicted_aspects.size(-1) != len(EXPERT_NAMES):
        raise ValueError("The final aspect dimension must contain four values.")

    task_loss = (predicted_aspects - target_aspects).square().sum(dim=-1).mean()
    balance_loss = dense_routing_balance_loss(routing_weights, token_mask)
    return {
        "task_loss": task_loss,
        "balance_loss": balance_loss,
        "total_loss": task_loss + balance_coefficient * balance_loss,
    }


class IDDAMoEReference(nn.Module):
    """Reference composition of IDDA-MoE, pooling, and aspect projections."""

    def __init__(
        self,
        hidden_size: int,
        rank: int = 16,
        alpha: float = 32.0,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.idda_layer = IDDAMoELayer(
            hidden_size=hidden_size,
            rank=rank,
            alpha=alpha,
            dropout=dropout,
        )
        self.pooling = AttentionSequencePooling(hidden_size)
        self.aspect_heads = AspectHeads(hidden_size)

    def forward(
        self,
        token_states: Tensor,
        base_output: Tensor,
        section_ids: Tensor,
        role_ids: Tensor,
        token_mask: Optional[Tensor] = None,
        reference_states: Optional[Tensor] = None,
        reference_mask: Optional[Tensor] = None,
    ) -> Dict[str, Tensor]:
        routed = self.idda_layer(
            token_states=token_states,
            base_output=base_output,
            section_ids=section_ids,
            role_ids=role_ids,
            reference_states=reference_states,
            reference_mask=reference_mask,
        )
        pooled = self.pooling(routed["hidden_states"], token_mask)
        aspects = self.aspect_heads(pooled["section_hidden"])
        balance_loss = dense_routing_balance_loss(routed["routing_weights"], token_mask)
        return {
            "aspect_scores": aspects,
            "section_hidden": pooled["section_hidden"],
            "pooling_weights": pooled["pooling_weights"],
            "routing_weights": routed["routing_weights"],
            "balance_loss": balance_loss,
        }
