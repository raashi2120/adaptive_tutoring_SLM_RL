# Training run comparison: PPO without judge vs GRPO without judge

Simulator rewards are outcomes under the configured simulator; they are not measured gains in real learners.

## Run summary

| Metric | PPO without judge | GRPO without judge |
|---|---:|---:|
| Metrics file | artifacts\ppo_run_3\metrics.json | artifacts\grpo\metrics.json |
| Episodes | 50 | 21 |
| Simulated turns | 250 | 105 |
| Mean episode simulator reward | 0.222 | 0.219 |
| SD episode simulator reward | 0.092 | 0.108 |
| Median episode simulator reward | 0.236 | 0.240 |
| Min / max reward | -0.016 / 0.403 | -0.016 / 0.403 |
| Negative-reward episodes | 1 | 1 |
| Mean episode training reward | 0.222 | 0.219 |
| Mean start-to-end mastery delta | 0.222 | 0.219 |

## Action selection

| Action | PPO without judge count (%) | GRPO without judge count (%) |
|---|---:|---:|
| Quiz | 197 (78.8%) | 49 (46.7%) |
| Practice | 2 (0.8%) | 12 (11.4%) |
| Hint | 3 (1.2%) | 3 (2.9%) |
| Feedback | 48 (19.2%) | 41 (39.0%) |
| Example | 0 (0.0%) | 0 (0.0%) |

## Judge scores

No numeric per-turn judge scores were found in either file.

## Paired episode comparison

Matched starting states: **21**. Mean paired simulator reward difference (GRPO without judge minus PPO without judge): **0.002**; bootstrap 95% interval **[0.000, 0.004]**.
This is descriptive and only supports a fairer comparison when the simulator settings and evaluation protocol also match.

## Interpretation

Compare reward together with action mix and judge scores. A higher simulator reward alone does not show better tutoring: inspect whether the generated response fulfills its selected action and whether the same learners, simulator settings, judge setup, and evaluation protocol were used.
