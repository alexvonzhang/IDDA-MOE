"""Deterministic Hierarchical Alignment used after the four aspect heads."""

from __future__ import annotations

from typing import Dict, Mapping


SECTION_TYPES = ("prepared_remarks", "analyst_questions", "management_answers")


def _clip(value: float, lower: float, upper: float) -> float:
    return max(lower, min(upper, value))


def section_sentiment(
    stance: float,
    uncertainty: float,
    credibility: float,
    novelty: float,
    credibility_weight: float = 0.4,
    novelty_weight: float = 0.3,
    uncertainty_weight: float = 0.3,
    offset: float = 0.3,
) -> Dict[str, float]:
    """Map one 4D aspect vector to a modulated section score."""
    if not -2.0 <= stance <= 2.0:
        raise ValueError("stance must be in [-2, 2].")
    for name, value in {
        "uncertainty": uncertainty,
        "credibility": credibility,
        "novelty": novelty,
    }.items():
        if not 0.0 <= value <= 1.0:
            raise ValueError(f"{name} must be in [0, 1].")

    phi_raw = (
        credibility_weight * credibility
        + novelty_weight * novelty
        - uncertainty_weight * uncertainty
    )
    phi = _clip(phi_raw + offset, 0.0, 1.0)
    return {
        "phi_raw": phi_raw,
        "phi": phi,
        "section_score": stance * phi,
    }


def information_density_weights(
    content_token_counts: Mapping[str, int],
) -> Dict[str, float]:
    """Normalize non-stop-word token counts across the three call sections."""
    missing = set(SECTION_TYPES) - set(content_token_counts)
    if missing:
        raise ValueError(f"Missing content-token counts for: {sorted(missing)}")
    if any(content_token_counts[name] < 0 for name in SECTION_TYPES):
        raise ValueError("Content-token counts must be non-negative.")

    total = float(sum(content_token_counts[name] for name in SECTION_TYPES))
    if total == 0:
        raise ValueError("At least one section must contain a content token.")
    return {name: content_token_counts[name] / total for name in SECTION_TYPES}


def aggregate_call(
    section_aspects: Mapping[str, Mapping[str, float]],
    content_token_counts: Mapping[str, int],
) -> Dict[str, object]:
    """Aggregate section aspect vectors into the five-level call prediction."""
    missing = set(SECTION_TYPES) - set(section_aspects)
    if missing:
        raise ValueError(f"Missing aspect vectors for: {sorted(missing)}")

    weights = information_density_weights(content_token_counts)
    section_outputs: Dict[str, Dict[str, float]] = {}
    call_score = 0.0

    for name in SECTION_TYPES:
        aspects = section_aspects[name]
        output = section_sentiment(
            stance=float(aspects["stance"]),
            uncertainty=float(aspects["uncertainty"]),
            credibility=float(aspects["credibility"]),
            novelty=float(aspects["novelty"]),
        )
        output["information_density_weight"] = weights[name]
        section_outputs[name] = output
        call_score += weights[name] * output["section_score"]

    clipped_score = _clip(call_score, -2.0, 2.0)
    prediction = int(round(clipped_score))
    return {
        "sections": section_outputs,
        "call_score": call_score,
        "clipped_call_score": clipped_score,
        "prediction": prediction,
    }
