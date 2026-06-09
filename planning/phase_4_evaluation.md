# Phase 4: Evaluation

## Goal

Evaluate whether speculative decoding speedups are clinically meaningful, not just faster. The evaluation phase should merge generation outputs, timing, draft-token acceptance, and report-quality metrics.

## Planned Modules

Reusable code belongs under `src/medspec/evaluation/`:

```text
src/medspec/evaluation/
  schemas.py
  chexbert.py
  chexpert.py
  radgraph.py
  llm_audit.py
  merge.py
  bootstrap.py
```

The user-facing CLIs should be:

```text
scripts/evaluate_chexbert.py
scripts/evaluate_radgraph.py
```

Metric aggregation may be exposed through `scripts/make_figures.py` or a separate later script if needed.

## Evaluation Priority

Use this order:

1. CheXbert or CheXpert-label agreement as the primary clinical quality metric.
2. RadGraph F1 or RadCliQ as a secondary factuality metric if setup time allows.
3. LLM audit on a small fixed audit set for qualitative categories.
4. BLEU, ROUGE, or BERTScore only as optional appendix-style metrics.

## Efficiency Metrics

Required fields from inference:

- End-to-end latency.
- Time to first token when available.
- Decode time when available.
- Tokens per second.
- Generated token count.
- Peak GPU memory when available.
- Accepted draft tokens.
- Proposed draft tokens.
- Acceptance rate.

Derived metrics:

```text
speedup = baseline_latency_ms / speculative_latency_ms
acceptance_rate = accepted_tokens / proposed_tokens
visual_context_acceptance_gap =
  acceptance_rate(draft_image_target_image) -
  acceptance_rate(draft_noimage_target_image)
```

Compute latency and speedup against a matching baseline with the same target model, subset role, batch size, max tokens, GPU type, and sampling parameters.

## Quality Metrics

Primary output rows should include:

```json
{
  "run_id": "...",
  "study_id": "s00000000",
  "condition": "draft_image_target_image",
  "reference_labels": {},
  "generated_labels": {},
  "chexbert_macro_f1": 0.0,
  "chexbert_micro_f1": 0.0,
  "chexbert_positive_f1": 0.0,
  "chexbert_per_label": {},
  "false_positive_labels": [],
  "missed_positive_labels": [],
  "radgraph_f1": null,
  "radcliq": null,
  "llm_audit_score": null
}
```

If using a labeler that produces uncertain labels, document the mapping. A reasonable first pass is to evaluate positive findings as the primary signal and report how uncertain labels were handled.

## Quality-Retained Speedup

Mark a condition as quality-preserving only if it is faster and does not materially reduce clinical quality.

Default rule:

```text
quality_retained = speedup > 1.0 and absolute_macro_f1_drop <= 0.01
```

Also report bootstrap confidence intervals where possible. If speculative decoding is expected to be lossless for a condition, still compute empirical quality metrics because multimodal input routing, processors, and deterministic settings can introduce practical differences.

## LLM Audit Set

Use a fixed 50-100 study audit set. Include all main conditions for the same studies.

Audit categories:

- Major finding recall.
- False positive findings.
- Impression correctness.
- Generic no-image behavior.
- Refusal or hedging.
- Clinically unacceptable report.

Suggested prompt:

```text
You are evaluating a generated chest X-ray report against a reference radiology report.
Judge clinical correctness, not wording similarity.

Reference report:
{reference_report}

Generated report:
{generated_report}

Return JSON with:
- major_finding_recall: 1-5
- false_positive_safety: 1-5
- impression_correctness: 1-5
- overall_acceptability: 1-5
- brief_error_summary: string
```

The LLM audit should support the qualitative discussion, not replace automatic clinical metrics.

## Merged Metrics Schema

Create one row per study per condition:

```json
{
  "run_id": "...",
  "study_id": "s00000000",
  "model_pair": "...",
  "target_model": "...",
  "draft_model": "...",
  "condition": "...",
  "gpu_type": "a100",
  "batch_size": 1,
  "num_speculative_tokens": 4,
  "latency_total_ms": 0,
  "tokens_per_second": 0.0,
  "accepted_tokens": 0,
  "proposed_tokens": 0,
  "acceptance_rate": 0.0,
  "generated_length_tokens": 0,
  "chexbert_macro_f1": 0.0,
  "chexbert_positive_f1": 0.0,
  "radgraph_f1": null,
  "quality_retained": true
}
```

Save merged results as both JSONL and CSV:

```text
results/<run_id>/merged_metrics.jsonl
results/<run_id>/merged_metrics.csv
```

## Statistical Reporting

For paper-ready results:

- Use paired comparisons by `study_id`.
- Report median and IQR for latency.
- Report mean with bootstrap confidence intervals for acceptance and quality metrics.
- Bootstrap over studies, not generated tokens.
- Keep failed rows visible with error categories rather than silently excluding them.

## Done Criteria

- Generated reports can be matched to reference reports by `study_id`.
- Clinical-label metrics are computed for every completed generation row.
- Efficiency and quality metrics are merged into one table.
- Quality-retained speedup is computed with a documented threshold.
- Evaluation failures are logged with actionable error messages.
