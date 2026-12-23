# Confounding Masquerading as Improvement

Kihun Rhee · Sole author · Machine Learning for Healthcare 2026 · PMLR 340, 1689–1725

[Proceedings](https://proceedings.mlr.press/v340/rhee26a.html) · [Full paper](https://raw.githubusercontent.com/mlresearch/v340/main/assets/rhee26a/rhee26a.pdf) · [Table 6 transcription](../results/mlhc-table-6.csv) · [Evaluation](../cases/evaluation.py) · [Six checks](evaluation.md)

## What was being compared?

I studied sequential antithrombotic decisions after ischemic stroke. The two steps represent acute care and discharge. I compared the estimated value of a learned policy with the value of physician care. A positive gap means the evaluator favored the learned policy under that particular scoring rule.

I first compared five algorithm families under a common reward. I then held the conservative Q-learning configuration fixed (α = 4) for the main reward analysis. Each reward condition defines a learning and evaluation experiment. The policy is held fixed within its FQE step. Holding the CQL configuration constant across conditions does not imply identical learned decisions. The five rows below belong to the same post-2018, three-month analysis. They exclude the preliminary experiments and the one-year follow-up cohort.

## Why use a second evaluator?

Using the policy's own Q-function to score its actions risks carrying its estimation errors into evaluation. Fitted Q-evaluation (FQE) learns a separate action-value function for the fixed target policy. At discharge the target equals the terminal reward. One step earlier, it uses the expected next value under that policy. Maximizing over the evaluator’s own action values would silently change the policy being evaluated.

```text
target at discharge = terminal reward
target at acute care = intermediate reward + 0.99 × Σₐ π(a | discharge) Q_eval(discharge, a)
value gap = estimated policy value − estimated value of physician care
```

[Evaluation targets](../cases/evaluation.py) · [Checks for policy averaging and terminal states](../tests/test_evaluation.py) · [Methods, pp. 5–7](https://raw.githubusercontent.com/mlresearch/v340/main/assets/rhee26a/rhee26a.pdf#page=5)

## How the two networks differ

The [PyTorch reference](../cases/model.py) illustrates a single greedy policy and an independently initialized evaluator. The published estimates below come directly from Table 6. The reference includes no clinical records, fitted weights, behavior-policy estimator or cohort construction. It cannot regenerate those estimates.

Each row of `Transitions` contains a state, a logged action, a complete reward, a successor state and a terminal flag. The caller puts the decision phase into the state alongside information available at that time. The six actions use a common ordering across both networks. For acute rows the successor represents discharge. For discharge rows the terminal flag prevents any evaluation of the successor, even if its placeholder values are missing.

Both networks map a state of width *D* through two ReLU layers of width 128 to six real-valued action scores. The MLP widths, Double DQN backup, Adam learning rate and hard target refresh every 100 updates are choices for this reference implementation. The six-action setting, discount of 0.99 and headline CQL coefficient of 4 follow the study.

### Learning an action rule

For a logged state and action `(s, a)`, `DiscreteCQL` uses the online learner to choose the successor action and a lagged copy to score it. The conservative term discourages high scores for actions with little support in the logged data. The sum covers all six actions exactly.

```text
a_next = argmax_b Q_online(s_next, b)
y      = reward + 0.99 × Q_target(s_next, a_next)    [acute]
y      = reward                                       [discharge]

loss   = mean((Q_online(s, a) − y)²)
       + 4 × mean(logsumexp_b Q_online(s, b) − Q_online(s, a))
```

### Evaluating the frozen rule

`learner.freeze_policy()` copies the learner and disables gradients. `FittedQEvaluation(policy)` creates a fresh evaluator and its own lagged target network. The frozen policy chooses the action. The evaluator supplies the value, even when one of its other action scores is larger.

```text
a_next = frozen_policy(s_next)
y      = reward + 0.99 × Q_eval_target(s_next, a_next)    [acute]
y      = reward                                            [discharge]

loss   = mean((Q_eval_online(s, a) − y)²)
```

Each trainer’s `update(batch)` applies gradients only to its own online network. The regression targets are detached. `policy_values(initial_state)` returns per-state estimates for the learned policy. A policy gap would additionally require a physician reference on the same population under the same scoring rule.

The [scalar Bellman calculation](../cases/evaluation.py) also supports stochastic policies. A [test with known action values](../tests/test_model.py) checks that the neural evaluator gives the same target for a one-hot policy. Other tests check gradient isolation and terminal masking with synthetic inputs.

## Where does prognosis enter?

Three-month disability partly reflects how ill someone was to begin with. A reward derived from disability can therefore carry prognostic information into the comparison. I replaced the terminal score with the difference between predicted and observed disability on the modified Rankin Scale (mRS), divided by six. The baseline predictions were cross-fitted. The standard score also includes a death penalty and a favorable-outcome bonus, so the intervention changes the reward definition.

The END term adds a penalty for early neurological deterioration to the standard intermediate reward. Its adjusted version subtracts the predicted probability of deterioration from the observed event indicator before applying the penalty. The main question is whether the conclusion survives these changes.

```text
standard terminal = −mRS / 6 − 0.3 × 1[mRS = 6] + 0.1 × 1[mRS ≤ 1]
residual terminal = (predicted mRS − mRS) / 6
raw END increment = −0.2 × END
adjusted increment = −0.2 × (END − predicted END risk)
```

`terminal_reward` and `end_increment` accept external predictions. For residual scores those predictions must come from models fitted outside the subject’s fold. The END increment is only one part of the intermediate reward. The reference requires the complete reward as input.

| Terminal score | Additional END term | FQE gap | Reported 95% CI |
|---|---|---:|---:|
| Standard | None | +0.0069 | [+0.0001, +0.0140] |
| Standard | Raw | +0.0101 | [+0.0058, +0.0145] |
| Residual | None | +0.0033 | [−0.0011, +0.0077] |
| Residual | Raw | −0.0065 | [−0.0111, −0.0019] |
| Residual | Residual | +0.0025 | [−0.0024, +0.0075] |

[Reward definitions](../cases/rewards.py) · [Published Table 6, PDF p. 24](https://raw.githubusercontent.com/mlresearch/v340/main/assets/rhee26a/rhee26a.pdf#page=24)

## What changed the interpretation?

Within the raw END condition, changing the terminal reward moves the gap from +0.0101 to −0.0065. Without END the corresponding change is smaller. The difference between these two changes is the interaction. The fifth row asks a separate question about adjusting both reward components.

```text
Terminal contrast without END    +0.0033 − (+0.0069) = −0.0036
Terminal contrast with raw END   −0.0065 − (+0.0101) = −0.0166
Interaction                      −0.0166 − (−0.0036) = −0.0130
```

The calculations use the displayed precision of Table 6. In particular, the raw END contrast is −0.0166 from the table and −0.0167 from unrounded estimates in the paper (p. 9). The units are reward units. Subtracting endpoints of two confidence intervals would not give the paired interval for a contrast.

## What would support a clinical claim?

After adjusting both components, the interval crosses zero. A separate treatment-effect analysis and direct checks of ischemic recurrence also failed to support an overall advantage. These complementary analyses have their own cohorts and assumptions. The agreement is qualitative.

Outcome residualization may remove some treatment-related variation. It does not establish a causal effect or rule out benefit. The reported intervals use five patient-level folds repeated over three seeds. The training sets overlap, so the fifteen results are dependent. Subgroup findings motivate prospective tests.

[Figure 2 and triangulation](https://raw.githubusercontent.com/mlresearch/v340/main/assets/rhee26a/rhee26a.pdf#page=10) · [Cross-validation assumptions](https://raw.githubusercontent.com/mlresearch/v340/main/assets/rhee26a/rhee26a.pdf#page=37)

## Reproduce the public calculation

```bash
python -m cases.evaluation
python -m unittest discover -s tests -p 'test_evaluation.py' -v
python -m unittest discover -s tests -p 'test_rewards.py' -v
```

These commands require Python 3.10 or later and use only the standard library. They recalculate contrasts from the published table and check arithmetic on supplied numbers. The paired fold and seed estimates needed to quantify uncertainty in the contrasts are absent.

The [two-state example](../example.py) uses full action coverage and a deterministic transition. After 100 CQL updates it freezes the policy. For its actions at the two states the exact return is the first payoff plus 0.99 times the second payoff. The evaluator gets 200 updates on the same twelve transitions. This deliberately small example uses a learning rate of 0.002 and refreshes targets every 10 updates. The constructor defaults above are unchanged. The output measures numerical error in a fully specified toy problem.

The model tests verify the Bellman targets, gradient paths, scheduled target refresh and immutability of the policy after both optimizers step.

```bash
python -m pip install -r requirements.txt
python example.py
python -m unittest discover -s tests -p 'test_model.py' -v
```

## Redrawing the architecture

The source for the CQL and FQE diagram is [architecture.tex](../figures/architecture.tex).

The README includes the finished diagrams. To edit them, use pdfLaTeX with TikZ, AMS math and symbols, Latin Modern and Helvetica (PSNFSS). Run these commands from the repository root.

```bash
python -m pip install "pymupdf>=1.24.3"
python figures/render.py
```

The [renderer](../figures/render.py) compiles the source with shell escape disabled and converts the math and labels to SVG paths. This keeps the lettering in place when a reader has different fonts installed.
