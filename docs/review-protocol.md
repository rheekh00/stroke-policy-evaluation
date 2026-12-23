# Which decisions should experts review?

**Proposed study with a synthetic example.** [Appendix T of the MLHC paper](https://raw.githubusercontent.com/mlresearch/v340/main/assets/rhee26a/rhee26a.pdf#page=36) examined cases where a learned policy and recorded care differed. This follow-up proposal asks how to estimate an error rate across *all* eligible decisions when disagreements receive extra review. All counts below are invented. No expert review was conducted for this example.

![Synthetic review sampling. Disagreements make up one fifth of eligible decisions but two thirds of the review sample. The sample error rate is 30% and the standardized estimate is 16%.](../figures/review_sampling.svg)

## Define two comparisons before sampling

1. **Selection.** Did the frozen policy choose the same action as the recorded clinician at this decision time? This defines the sampling stratum.
2. **Evaluation.** Did a separate, frozen binary classifier and the adjudicating panel agree on whether the recorded action was appropriate? A mismatch counts as one classification error.

Agreement on an action gives no guarantee of appropriateness. The target is the fraction of eligible decisions for which the classifier would disagree with the panel under complete review. Each decision has equal weight. A person with two eligible decisions contributes twice.

## Why the denominator matters

| Policy vs. recorded action | Eligible | Selected | Inclusion probability | Errors | Within-stratum rate |
|---|---:|---:|---:|---:|---:|
| Agreement | 800 | 40 | 5% | 4 | 10% |
| Disagreement | 200 | 80 | 40% | 32 | 40% |

The review sample contains 36 errors in 120 decisions, or **30%**. Disagreements account for two thirds of the sample but only one fifth of the eligible population. Weighting each stratum’s error rate by its share of eligible decisions gives **16%**.

$$
\widehat p = \sum_h \frac{N_h}{N}\frac{e_h}{n_h}
= \frac{800}{1000}\frac{4}{40} + \frac{200}{1000}\frac{32}{80}
= 0.16 .
$$

Here $N_h$ counts eligible decisions, $n_h$ counts sampled decisions with complete review, and $e_h$ counts classification errors in that sample. Within each stratum the design draws a fixed number uniformly without replacement. Each selected agreement represents 20 eligible decisions and each selected disagreement represents 2.5. These are inverse **sampling** probabilities. They correct the sampling mix under this design. They cannot establish treatment effects or correct systematic panel error.

**If only disagreements are reviewed**, the observed rate for that stratum remains 40%. Here the agreement stratum has zero inclusion probability. The overall rate cannot be estimated from this design alone.

## Proposed review procedure

1. Split development and evaluation by person before selecting cases. Freeze the policy, classifier, eligibility rules and adjudication rubric. Build the full evaluation frame with one unique key per eligible decision. Record the decision time and the information available then.
2. Prespecify stratum sizes and draw once within each stratum. Store the frame version, seed, allocation, selected keys and inclusion probabilities. Keep any cases used to develop the rubric outside this frame.
3. Randomize presentation order. Two reviewers independently assess the candidate action using only information available at the decision. Hide the sampling stratum, classifier predictions, later outcomes and other ratings. Omit explicit source labels. Since every candidate is a recorded action, reviewers may still infer its origin. Record each judgment and its rationale before discussion.
4. Retain the original ratings. Refer conflicting binary judgments to a third blinded reviewer for adjudication. If either reviewer abstains or the third reviewer cannot settle a disagreement, retain the case as unresolved. Track insufficient information and out-of-scope decisions separately. Never code abstention as a negative rating or silently replace an unreviewable case.
5. Report the fraction assessable among sampled decisions, pre-adjudication agreement among independently rated pairs, and classifier error among resolved cases, each by stratum. With missing judgments, the last quantity describes a narrower population. The complete-review calculation below stops until every selected key has a reference. Any extension to all eligible decisions would need explicit assumptions about missing ratings.

A full study would quantify sampling uncertainty under the prespecified design, accounting for sampling without replacement and repeated decisions within people. This illustration computes point estimates only.

## Check the arithmetic

From the repository root, use Python 3.10 or later with the standard library.

```bash
python -m cases.review_sampling
python -m unittest discover -s tests -p 'test_review_sampling.py' -v
```

In [the implementation](../cases/review_sampling.py), `summarize(EXAMPLE)` uses fixed counts. Independently, `draw_stratified` selects keys before seeing any judgments, and `count_reviews` requires one complete judgment per selection. The [tests](../tests/test_review_sampling.py) enumerate every possible draw from a five-decision frame to check that the standardized estimate averages to the known population rate. A single draw can differ from that rate.

[Back to the overview](../README.md) · [Evaluation of the original policy](evaluation.md)
