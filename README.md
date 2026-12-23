# Confounding Masquerading as Improvement

**Kihun Rhee** · Sole author · [MLHC 2026](https://proceedings.mlr.press/v340/rhee26a.html)  
Offline policy evaluation for stroke treatment decisions

Using records from 44,894 patients with ischemic stroke, I compared antithrombotic treatment policies learned through offline reinforcement learning with physicians’ decisions. When I changed how the reward scored disability at three months, the estimated advantage changed sign. With the same penalty for early neurological deterioration (END), the gap went from **+0.0101 to −0.0065 reward units**.

![Estimated policy value minus physician value with reported 95% confidence intervals, grouped by the END penalty.](figures/reward.svg)

These are fitted Q-evaluation (FQE) estimates from [Table 6, p. 24](https://raw.githubusercontent.com/mlresearch/v340/main/assets/rhee26a/rhee26a.pdf#page=24). Adjusting both reward components gave +0.0025 (95% CI −0.0024 to +0.0075). The study did not establish a treatment benefit. The [notebook](results/reward-audit.ipynb) recalculates contrasts from the [published estimates](results/mlhc-table-6.csv). The patient trajectories and trained policies are unavailable here.

## A counterexample with identical prognosis

Two things change when the standard terminal reward is replaced. The new score subtracts the observed disability grade from the predicted grade, then divides by six. It also drops the original bonus for a favorable outcome and the extra penalty for death.

To isolate the second change, I assigned the same predicted grade of 3 to four hypothetical outcomes. Higher scores are better.

| Pair | Observed grades | Mean standard score | Mean residual score |
|---|---|---:|---:|
| X | 3 and 4 | −0.5833 | −0.0833 |
| Y | 0 and 6 | −0.6000 | 0.0000 |
| **X minus Y** | | **+0.0167** | **−0.0833** |

The common prediction cancels in the difference. Removing the bonus and penalty alone reverses the ranking. In the study, a different reward could also change which policy was learned. The published comparison cannot tell us how much of the reversal came from prognosis alone.

To run the [counterexample](cases/diagnostics.py), recalculate the [four-cell interaction](cases/evaluation.py) and redraw the plots, use Python 3.10 or later from the repository root. These commands need only the standard library.

```bash
python -m cases.diagnostics
python -m cases.evaluation
python plot.py
```

Using the rounded table entries, replacing the terminal score changes the estimated gap by −0.0036 without the END penalty and −0.0166 with it. Their difference is **−0.0130 reward units**. The individual confidence intervals do not supply the covariance needed to estimate uncertainty in that contrast. [Study design and rounding](docs/method.md) · [Six evaluation checks](docs/evaluation.md)

## Checking the evaluator against a known return

![The learner selects actions with its online network. The evaluator follows the frozen policy. Each has a separate target network.](figures/architecture.svg)

In the [PyTorch implementation](cases/model.py), conservative Q-learning (CQL) selects the next action with the online network. FQE follows a frozen policy. If the evaluator maximized its own values, it could silently switch to a different policy.

The [CPU example](example.py) uses two synthetic states and six actions per state. Every first action leads to the second state, so the return of any frozen policy can be calculated exactly. The script prints its actions and the absolute error of the fitted value over 200 updates. This example is separate from the clinical study.

```bash
python -m pip install -r requirements.txt
python example.py
python -m unittest discover -s tests -v
```

[Model tests](tests/test_model.py) cover terminal states, target synchronization and policy isolation. A [separate sampling proposal](docs/review-protocol.md) examines how oversampling disagreements affects a classifier error estimate. It uses synthetic counts.

## Citation

Kihun Rhee. [Confounding Masquerading as Improvement: A Systematic Evaluation of Offline Reinforcement Learning for Stroke Antithrombotic Treatment in a 129,000-Patient Registry](https://proceedings.mlr.press/v340/rhee26a.html). Proceedings of the 11th Machine Learning for Healthcare Conference, PMLR 340, 1689–1725, 2026.
