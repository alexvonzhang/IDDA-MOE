# IDDA-MoE Reference

This repository provides a concise reference implementation for the paper
**"IDDA-MoE: Interaction-Driven and Discourse-Aware LLMs for Financial
Sentiment Analysis."** It is intended to clarify the core architecture,
hierarchical aggregation, and annotation procedure described in the paper. It
is not a full reproduction package.

## Contents

- `idda_moe.py`: metadata-conditioned dense MoE routing, expert-wise
  Interaction-Aware Cross-Attention (IA-CA), attention pooling, four aspect
  heads, and the dense-routing balancing loss.
- `hierarchical_alignment.py`: deterministic aspect-to-section and
  section-to-call aggregation.
- `annotation/annotation_prompt.md`: rule-bound reference prompt for the
  Micro-Level four-dimensional annotation.
- `annotation/annotation_examples.json`: seven synthetic annotation cases.
- `examples/synthetic_call.json`: one synthetic call showing the expected
  section, speaker, reference-context, and annotation structure.

## Method correspondence

The reference code follows the paper's default configuration: four semantic
experts, LoRA rank `r=16`, scaling factor `alpha=32`, dropout `0.1`, and dense
routing balance coefficient `lambda=0.01`. The four outputs are stance in
`[-2, 2]` and uncertainty, credibility, and novelty in `[0, 1]`.

The Micro-Level continuous targets supervise the four aspect heads. The
Human-assigned Macro-Level label is reserved for model selection and evaluation
and is not included in the aspect-regression loss. GPT-4o serves as the
rule-bound Teacher LLM, and its continuous outputs are retained only after
human auditing of ordinal consistency and categorical boundaries.

## Scope

The code operates on hidden states produced by a frozen language-model
backbone and exposes the paper's proposed modules. The proprietary earnings-call
corpus, Expert-Annotated Interaction Matrix, production training pipeline,
trained checkpoints, and commercial evaluation data are not included. All
examples in this repository are synthetic and do not represent study samples.

The reference modules use Python and PyTorch. This repository does not grant an
open-source license; all rights are reserved. No rights are granted for the
proprietary data or other materials that are not included here.

## Citation

```bibtex
@article{zhang2026iddamoe,
  title   = {IDDA-MoE: Interaction-Driven and Discourse-Aware LLMs for Financial Sentiment Analysis},
  author  = {Zhang, Mingfei and Hu, Zheng and Lu, Xin and Lai, Tingwu and Huang, Jiaming and Pan, Yongsen and Ren, Fuji},
  year    = {2026},
  note    = {Manuscript}
}
```
