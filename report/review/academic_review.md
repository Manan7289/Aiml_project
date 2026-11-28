# Internal review: CadastraAI mini-project report (CSET312)

Reviewer pass using the academic-writing skill (REVIEW mode, then POLISH). Text reviewed: the report as built by
`report/build_report.py` on 28 Nov 2026 (40 pages, teacher's template).

## Summary of the submission

The report takes the machine-learning core of an SIH 2026 cadastral-mapping system (building segmentation on
Inria, 8-class land cover on UAVid) and re-evaluates it on held-out test sets split by whole tile / flight. It
compares a Random Forest, the hackathon U-Net, a retrained U-Net, SegFormer-B2, and (version 2) SegFormer with an
edge head and a larger SegFormer-B4, plus ensembles, multi-scale inference, post-processing, robustness to
degraded imagery and CPU deployment. Headline: building IoU 0.795 vs 0.748 (paired bootstrap gain +0.047,
95% CI +0.041 to +0.055) with the building count within 1% of the truth; drone mIoU 0.702 vs 0.642.
My own reading agrees with the authors' framing; the contribution is an honest, controlled evaluation plus one
method change (the edge head) that fixes building counting.

## Findings

### Fatal
None. The headline claims are supported by test-set results with paired confidence intervals.

### Major
1. **Confound in E2 (Table 2, Discussion "What the new pipeline added").** E2 changes the training pipeline *and*
   more than doubles the training data (70 vs 30 tiles), yet Table 2 labels its purpose "effect of the pipeline"
   and the Discussion attributes the gain to the pipeline. The same-data control (E2a) was configured but not run.
   *Fix (actionable):* relabel as "pipeline and data together", say so in the Discussion, and list E2a under
   Remaining Work.
2. **Causal language beyond the evidence.** Several explanations are stated as fact without an ablation:
   colour augmentation "taught" E3 robustness (E3 differs from E1 in architecture, data and pipeline);
   the edge head improves IoU "because" of the weighted gaps; self-attention as the reason SegFormer wins;
   rare-class sampling as the reason for the people / parked-car gains; int8 failure "because" of attention
   activations; E1b's 0.006 difference read as a gain from colour invariance. *Fix:* keep each explanation,
   hedge once ("consistent with", "a likely reason"), and say what would test it.
3. **Abstract mixes evaluation protocols.** 0.795 and 0.748 are with flip TTA and a validation-tuned threshold;
   0.407 (Random Forest) has no TTA. *Fix:* state the protocol in the abstract.
4. **Many comparisons, no word on multiplicity (Section 3.8.4).** Nine variants are compared against two
   references. *Fix:* say which comparisons were planned (new models vs E1, E5 vs E3) and that the intervals
   are not adjusted for multiple comparisons.

### Minor (batched)
- "SpaceNet rule" named without a citation: added Van Etten et al. 2018 (verified, arXiv:1807.01232).
- Rhetorical sub-heading "How sure are the gains?" changed to a descriptive one.
- E6 called "a lower bound" on what the larger model gives; it is an indication, not a bound.
- Problem statement quotes the hackathon validation IoU 0.740, which coincides with the test IoU at threshold 0.5
  in Table 4; say "on their own validation patches" to avoid confusion.
- Spaced hyphens used as dashes throughout (" - "); several replaced by commas or parentheses where they
  carried an aside.
- "honestly" / "properly" used as intensifiers in the introduction; replaced by what was actually done.
- CPU timings: two benchmark runs differed by up to 50% for one model; the text claimed 10-20% run-to-run
  variation. Re-measured on an idle machine; the claim is updated to the measured spread.

## Reference check (scripts/check_refs.py)

14 of 16 VERIFIED against Crossref / OpenAlex by title + year. [9] and [10] matched their arXiv versions
(2017 / 2016); the report cites the ICLR versions (2019 / 2017), which is correct. [11] NOT-FOUND by the script,
hand-verified on OpenAlex (NeurIPS 2017). [13] (SVAMITVA scheme) and [14] (segmentation-models-pytorch GitHub)
are not papers; both hand-verified. No [VERIFY] markers remain.

## Dimension scores (course-report lens)

| Dimension | Score | Reason |
|---|---|---|
| Significance | Good | Fixes a real cadastral need (building counts) and measures it |
| Soundness | Good after fixes 1-2 | Held-out splits, val-only selection, paired CIs; one confound, some causal overreach |
| Novelty / positioning | Adequate | Course study; the edge-head idea is credited to U-Net [1] |
| Clarity | Good | Clear structure; minor dash and heading issues |
| Reproducibility | Very good | Configs in code, seeds, CI-tested code, every number from a results file |
| Limitations | Good | Concrete (benchmark cities, single seed, shortened E6) |

## Triaged fix plan

1. Major 1 (relabel E2, Discussion sentence, Remaining Work item) - small effort.
2. Major 3 (abstract protocol) - small.
3. Major 2 (hedge six causal sentences) - small.
4. Major 4 (multiplicity sentence) - small.
5. Minor batch.
