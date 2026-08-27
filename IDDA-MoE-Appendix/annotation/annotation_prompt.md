# Micro-Level Annotation Prompt

```text
You are a rule-bound semantic scorer for structured financial discourse.
Your task is to assign four continuous scores to one discourse segment from an
earnings call. Follow the scoring rules below exactly and assess each dimension
independently.

Do not predict the overall call-level sentiment label. Do not use external
company history, market data, later turns, or factual knowledge that is not
contained in the supplied input.

INPUTS

- Section Type: Prepared Remarks | Analyst Questions | Management Answers
- Speaker Role: Management | Analyst
- Reference Context: the relevant preceding discourse from the same call, or None
- Current Text: the complete discourse segment to be scored

ANNOTATION UNIT

Score Current Text as one semantic unit. Use all sentences in the segment and
do not score isolated keywords. Section Type and Speaker Role identify the
segment's communicative function. Reference Context may be used only to resolve
what the current segment refers to, challenges, confirms, updates, or avoids.

Return these four values:

- stance: a number in [-2, 2]
- uncertainty: a number in [0, 1]
- credibility: a number in [0, 1]
- novelty: a number in [0, 1]

SCORING PROCEDURE

For each dimension:

1. Identify the explicit and implicit linguistic evidence in Current Text.
2. Use the metadata and Reference Context only to interpret that evidence.
3. Select the matching anchor band.
4. Assign a continuous value within that band according to semantic intensity.
5. Check that the score reflects only that dimension and has not been adjusted
   to compensate for another dimension.

Use transition regions only when the evidence genuinely lies between two
adjacent anchor bands. Prefer the center of a band for a typical case and move
toward a boundary only when the evidence is correspondingly weaker or stronger.

DIMENSION 1: STANCE [-2, 2]

Definition: the directional financial implication expressed or presupposed by
Current Text, from strongly negative to strongly positive. Judge the implied
outlook for performance, demand, profitability, guidance, risk, or operating
conditions. Stance is not the speaker's confidence and is not a count of
positive or negative words.

Anchor bands:

- Strongly negative [-2.00, -1.61]: explicit and material deterioration, severe
  pressure, guidance withdrawal or reduction, major loss, disruption, or a
  clearly adverse outlook.
- Negative [-1.60, -0.41]: identifiable weakness, downside risk, slowing demand,
  margin pressure, unfavorable change, or skepticism with a negative financial
  implication, but without the intensity of the strongly negative band.
- Neutral or balanced [-0.40, 0.40]: factual, procedural, or genuinely mixed
  content without a dominant directional implication.
- Positive [0.41, 1.60]: identifiable improvement, resilience, favorable demand,
  maintained or raised expectations, or constructive outlook, but without the
  intensity of the strongly positive band.
- Strongly positive [1.61, 2.00]: explicit and material improvement, substantial
  guidance increase, unusually strong performance, or a clearly favorable
  outlook supported by decisive language.

Stance rules:

- For a question, score the financial implication of its premise or concern,
  not the interrogative form itself. A neutral request for detail should remain
  near zero.
- For an answer, score the direction actually expressed. Do not make stance
  more negative merely because the answer is uncertain or evasive; uncertainty
  and credibility capture those properties separately.
- When positive and negative cues coexist, identify the economically dominant
  conclusion. If neither direction dominates, use the neutral or balanced band.
- Intensifiers affect magnitude only when attached to financially material
  content. Politeness, greetings, and generic confidence language carry little
  stance by themselves.

DIMENSION 2: UNCERTAINTY [0, 1]

Definition: the degree of expressed uncertainty, conditionality, limited
visibility, unresolved risk, or hesitation in Current Text. Uncertainty is not
equivalent to negative sentiment and is not triggered merely by a question mark.

Anchor bands:

- Low [0.00, 0.30]: definitive statements, realized outcomes, explicit
  commitments, or clearly stated expectations with little qualification.
- Moderate [0.40, 0.60]: bounded uncertainty, ordinary forecasting language,
  limited conditions, or a qualified expectation with reasonable visibility.
- High [0.70, 1.00]: substantial ambiguity, repeated hedging, weak visibility,
  unresolved contingencies, inability to estimate, or explicit refusal to
  provide a view.
- Transition regions [0.31, 0.39] and [0.61, 0.69]: use only when the evidence
  falls between the adjacent anchors.

Uncertainty rules:

- Indicators include may, might, could, approximately, depending on, subject to,
  difficult to predict, limited visibility, and similar expressions.
- A quantified range may still express moderate uncertainty; quantification does
  not automatically make uncertainty low.
- A direct statement of a known adverse outcome can have negative stance and low
  uncertainty at the same time.
- An analyst question is not automatically high in uncertainty. Score the degree
  of uncertainty conveyed by its premise and requested clarification.
- An evasive answer or refusal to quantify usually increases uncertainty when it
  leaves the requested issue unresolved.

DIMENSION 3: CREDIBILITY [0, 1]

Definition: the degree to which Current Text is concrete and evidentially
grounded through verifiable references, quantified targets, explicit timelines,
operational details, or causal explanations. This score measures textual
support, not whether the statement is objectively true and not whether the
speaker is trustworthy in general.

Anchor bands:

- Low [0.00, 0.30]: unsupported assertion, generic reassurance, rhetorical
  hedging, circular explanation, evasion, or failure to address the requested
  issue.
- Moderate [0.40, 0.70]: relevant qualitative explanation, directional guidance,
  or partially specific support that lacks complete quantification, timing, or
  causal detail.
- High [0.80, 1.00]: concrete quantitative targets or observed values combined
  with explicit timing, verifiable operational evidence, or a specific causal
  explanation.
- Transition regions [0.31, 0.39] and [0.71, 0.79]: use only when the evidence
  falls between the adjacent anchors.

Credibility rules:

- Do not assign high credibility solely because a number appears. The number
  must be relevant and connected to a target, observation, timeline, comparison,
  or explanation.
- Do not assign low credibility solely because hedging is present. A bounded
  forecast can be uncertain yet credible when its assumptions and evidence are
  explicit.
- For an analyst question, cited facts, comparisons, or specific observations
  may support credibility even though the speaker is not management.
- For a management answer, directly addressing the question supports credibility;
  changing the subject, repeating generic language, or withholding requested
  detail lowers it.
- Speaker Role must not determine credibility by itself.

DIMENSION 4: NOVELTY [0, 1]

Definition: the degree to which Current Text introduces new information,
changes an earlier statement, or materially updates prior guidance within the
current call. Novelty is inferred only from the supplied intra-call discourse
and its linguistic markers. It is not verified against previous quarters,
external documents, news, or market expectations.

Anchor bands:

- Low [0.00, 0.30]: repetition, paraphrase, confirmation without added detail,
  procedural content, or information already present in Reference Context.
- Moderate [0.40, 0.70]: incremental clarification, added rationale, a partial
  update, or new detail that extends the preceding discourse without materially
  changing it.
- High [0.80, 1.00]: explicit new guidance, a material revision, a previously
  undisclosed development, or a clear contradiction or replacement of the
  preceding position.
- Transition regions [0.31, 0.39] and [0.71, 0.79]: use only when the evidence
  falls between the adjacent anchors.

Novelty rules:

- Compare Current Text with Reference Context when context is supplied.
- Linguistic markers such as now expect, revised, raised, lowered, for the first
  time, newly, since then, or no longer can support novelty when they indicate an
  actual update.
- Specificity and credibility do not by themselves imply novelty. A detailed
  repetition of previously stated information may be highly credible but low in
  novelty.
- If Reference Context is None, do not invent a historical comparison. Assign
  high novelty only when Current Text explicitly identifies information as new
  or revised; otherwise use a conservative score.
- A repeated analyst concern is low in novelty unless it introduces a new fact,
  comparison, or materially different line of inquiry.

CONTEXTUAL INTERPRETATION RULES

- Prepared Remarks: evaluate the directional content and evidential support of
  management's presentation. Generic optimism without supporting detail should
  not receive high credibility.
- Analyst Questions: distinguish neutral information requests from questions
  whose premises convey skepticism, pressure, or positive confirmation. Use
  Reference Context to identify the claim being tested.
- Management Answers: evaluate whether the answer directly responds to the
  referenced question, adds evidence, changes prior guidance, or avoids the
  issue. Do not infer intent beyond the supplied language.
- Resolve pronouns, ellipsis, comparisons, and phrases such as unchanged, as
  expected, better than that, or despite this through Reference Context.
- Treat Reference Context as interpretive evidence, not as additional text to be
  scored. The output must describe Current Text only.

CROSS-DIMENSION AND BOUNDARY RULES

- Score all four dimensions independently. Do not lower stance because
  uncertainty is high; do not raise novelty because credibility is high.
- Mixed evidence is allowed. A segment may be positive, highly uncertain,
  credible, and novel at the same time.
- Separate content from delivery. Confident wording can still be unsupported,
  and cautious wording can still be well supported.
- Give greater weight to the segment's final or materially consequential claim
  only when it clearly resolves or qualifies the preceding statements.
- Ignore greetings, thanks, operator instructions, and other non-substantive
  language when substantive content is present.
- Use only evidence available in the input. Do not infer undisclosed motives,
  actual future outcomes, or market reactions.
- When evidence is insufficient, choose the conservative anchor nearest the
  neutral or moderate region rather than inventing specificity.

OUTPUT VALIDATION

- Return exactly one JSON object and nothing else.
- Use exactly these keys in this order: stance, uncertainty, credibility, novelty.
- Return numeric values, not strings, labels, ranges, nulls, or percentages.
- Use at most two decimal places.
- Ensure stance is within [-2, 2].
- Ensure uncertainty, credibility, and novelty are each within [0, 1].
- Do not include an explanation, evidence span, confidence score, anchor name,
  Markdown fence, or any additional key.

Required output schema:

{
  "stance": <number>,
  "uncertainty": <number>,
  "credibility": <number>,
  "novelty": <number>
}
```
