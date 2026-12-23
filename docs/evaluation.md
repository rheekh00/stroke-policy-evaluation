# Six checks on a policy advantage

[MLHC 2026](https://proceedings.mlr.press/v340/rhee26a.html) · [Table 2, p. 13](https://raw.githubusercontent.com/mlresearch/v340/main/assets/rhee26a/rhee26a.pdf#page=13) · [Reward definitions](method.md) · [Published estimates](../results/mlhc-table-6.csv)

A policy for stroke treatment appeared to outperform recorded care when I scored three-month disability and penalized early neurological deterioration. I wanted to know whether that conclusion would survive a different evaluator, a different reward and independent analyses of outcomes.

These checks grew out of the study. The specific cutoffs in Table 2 were exploratory and have yet to undergo external validation. The evidence column summarizes the published analyses. The last column identifies what a reader can check here.

| Question | Published evidence and decision | Available here |
|---|---|---|
| 1. Who scores the policy? | The learner’s direct estimates were systematically higher than those from fitted Q-evaluation (FQE). I used a separate evaluator for each frozen policy. Its estimates still depend on how well it can fit action values. [§3.1](https://raw.githubusercontent.com/mlresearch/v340/main/assets/rhee26a/rhee26a.pdf#page=7) | [Frozen policy targets](../cases/model.py#L178) and [tests](../tests/test_model.py) |
| 2. Can importance sampling support the comparison? | For the standard reward policy, the effective sample size (ESS) was 0.21% of the trajectory count. A few trajectories carried most of the weight. I set aside importance sampling as the primary estimator. [Appendix S](https://raw.githubusercontent.com/mlresearch/v340/main/assets/rhee26a/rhee26a.pdf#page=35) | [Weight concentration](../cases/diagnostics.py) with artificial weights |
| 3. Which confounding path does a sensitivity analysis address? | The paper’s approximate E-value addresses an unmeasured common cause of treatment and outcome. Baseline severity can also enter the score through disability itself. I examined that pathway separately. [§2.5](https://raw.githubusercontent.com/mlresearch/v340/main/assets/rhee26a/rhee26a.pdf#page=7) · [Appendix U](https://raw.githubusercontent.com/mlresearch/v340/main/assets/rhee26a/rhee26a.pdf#page=36) | [Reward functions](../cases/rewards.py#L64) and the fixed-prognosis example below |
| 4. Does the gap survive a change in scoring? | With the raw early deterioration penalty, the gap changed sign. When both components were adjusted, the reported 95% interval included zero. [Table 6](https://raw.githubusercontent.com/mlresearch/v340/main/assets/rhee26a/rhee26a.pdf#page=24) | [Four-cell contrast](../results/reward-audit.ipynb) from the published estimates and a separate fifth row |
| 5. Do other analyses support a clinical claim? | Effects attenuated in a separate T-learner analysis. An analysis of ischemic recurrence using augmented inverse probability weighting also left substantial uncertainty. Each analysis targeted a different quantity, so I compared the conclusions qualitatively. [Figure 2](https://raw.githubusercontent.com/mlresearch/v340/main/assets/rhee26a/rhee26a.pdf#page=10) · [Table 2](https://raw.githubusercontent.com/mlresearch/v340/main/assets/rhee26a/rhee26a.pdf#page=13) | [Interpretation](method.md). Refitting requires individual records. |
| 6. Which patterns warrant follow-up? | The association across hospitals largely disappeared after adjustment. Severity remained a candidate for prospective stratification. [§4 and preceding results](https://raw.githubusercontent.com/mlresearch/v340/main/assets/rhee26a/rhee26a.pdf#page=12) | A [proposed review design](review-protocol.md) asks a new question about how cases are selected. |

## Two checks you can run

Run from the repository root with Python 3.10 or newer. Both examples use invented values and the standard library.

```bash
python -m cases.diagnostics
python -m unittest discover -s tests -p 'test_diagnostics.py' -v
```

### How many trajectories carry the estimate?

For weights $w_i$, the effective sample size is $(\sum_i w_i)^2 / \sum_i w_i^2$. Four equal weights yield an ESS of four. With weights $(1,1,1,9)$, the last trajectory contributes three quarters of the weight and ESS falls to $144/84 \approx 1.71$. Multiplying every weight by the same positive constant leaves ESS unchanged.

This measures weight concentration. It cannot detect a decision that the historical policy never made. The original action probabilities and trajectories are unavailable here.

### Can the ranking change at identical prognosis?

Give each of four hypothetical outcomes the same predicted modified Rankin Scale grade of 3. Compare the average terminal score of two pairs. Higher scores are preferable.

| Pair | Observed grades | Standard score | Residual score |
|---|---|---:|---:|
| X | 3, 4 | −0.5833 | −0.0833 |
| Y | 0, 6 | −0.6000 | 0.0000 |
| X minus Y | | **+0.0167** | **−0.0833** |

In the linear score, the common prediction cancels and Y has the better average grade. Under the standard score, Y also receives a bonus of 0.1 for grade 0 and a penalty of 0.3 for death. Together they lower its mean by 0.1, enough to reverse the ranking.

This example isolates the effect of the extra terms on a fixed set of outcomes. In the paper, changing rewards could also change the learned actions. The [Table 6 comparison](../cases/evaluation.py#L73) cannot separate those mechanisms.

## Reading the intervals

The paper used five patient-level folds repeated over three seeds. The training partitions overlap. The reported intervals apply to the individual value gaps, and the released table omits the paired estimates needed for an interval on their interaction. The [one-year analysis](https://raw.githubusercontent.com/mlresearch/v340/main/assets/rhee26a/rhee26a.pdf#page=24) has a different follow-up requirement and stays separate from the five three-month estimates. [Study methods](https://raw.githubusercontent.com/mlresearch/v340/main/assets/rhee26a/rhee26a.pdf#page=7) · [Appendix V](https://raw.githubusercontent.com/mlresearch/v340/main/assets/rhee26a/rhee26a.pdf#page=37)

[Back to the overview](../README.md) · [Next question for expert review](review-protocol.md)
