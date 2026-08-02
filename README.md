# A/B Test Analysis + the Peeking Problem

Full statistical treatment of a mobile game A/B test: hypothesis, power calculation, two-proportion tests, guardrail metrics, and a simulation showing exactly how much checking results daily and stopping early inflates the false-positive rate.

Built to answer: does moving a game's progression gate from level 30 to level 40 hurt retention, and how much would a team relying on "just peek at the dashboard daily" be fooling itself?

![False-positive rate inflation from peeking](charts/fpr_inflation.png)

## What it does

Uses the public [Cookie Cats](https://www.kaggle.com/datasets/mursideyarkin/mobile-games-ab-testing-cookie-cats) dataset (~90K mobile game users, randomized to `gate_30` or `gate_40`):

1. **Framing**: primary metrics `retention_1` / `retention_7`, guardrail metric `sum_gamerounds`, defined before looking at results
2. **Power calculation**: required sample size for both retention metrics, each scaled to its own baseline, checked against actual N
3. **Two-proportion z-tests** with 95% CIs for both retention metrics
4. **Guardrail check**: Mann-Whitney U test on game rounds played (after flagging and excluding one extreme outlier)
5. **Peeking simulation**: a hypothetical, properly designed sequential version of the `retention_7` test, showing what daily peeking would do to the false-positive rate and how a corrected boundary fixes it

## Results

- **retention_1**: gate_30 44.8% vs. gate_40 44.2%, diff = 0.59pp, 95% CI [-0.06pp, 1.24pp], p = 0.074. Not significant.
- **retention_7**: gate_30 19.0% vs. gate_40 18.2%, diff = 0.82pp, 95% CI [0.31pp, 1.33pp], p = 0.0016. Significant, gate_40 is worse.
- **Guardrail** (`sum_gamerounds`, outlier-excluded): Mann-Whitney p = 0.051. Borderline, no strong evidence the gate change tanks engagement.
- **Recommendation:** don't ship the gate_40 change. No next-day retention benefit, and a real hit to 7-day retention, the metric that actually reflects long-term player value.
- **Power:** `retention_1`'s dataset clears the ~9,742 users/arm required to detect a 2pp effect at 80% power. `retention_7` clears its own, separately-scaled ~24,658 users/arm required for a 1pp effect. Both results are real results, not underpowered shrugs.
- **Peeking simulation** (hypothetical: 14 simulated days at 1,800 users/group/day, 8,000 trials, true null, `retention_7`'s baseline): testing once at a fixed horizon gives a 4.5% false-positive rate, as expected. Checking daily and stopping at the first p<0.05 inflates that to **21.6%**, roughly 4-5x the nominal rate. A simulation-calibrated constant significance boundary (Pocock-style) brings it back to 5.0%. A simpler Bonferroni correction (alpha / 14) over-corrects to 2.2%, trading power for simplicity.

## What I learned

### MDE is a business number, not a statistics number
Alpha and power have soft conventions (5% and 80%). MDE doesn't, because it's supposed to represent the smallest effect the business actually cares about, chosen before looking at any data. Backing an MDE into the observed effect after the fact is circular: post-hoc power is a deterministic function of the p-value and can't tell you anything new.

### The same absolute effect means different things on different baselines
A 2pp MDE is a ~4.5% relative move against `retention_1`'s ~45% baseline, and a ~10.5% relative move against `retention_7`'s ~19% baseline. `retention_7`, the metric that actually drove the recommendation, needed its own power calculation scaled to its own baseline, not a borrowed number.

### A two-sided test proves "different," not "which way"
Rejecting the null on `retention_7` only certifies the rates are unequal. Direction came from the sign of the 95% CI, which sat entirely above zero, a more conservative route to the same conclusion than a one-sided test would have been.

### Peeking is correlated, not repeated
Daily peeks share nearly all their data with the look before, so they're highly correlated, not independent reruns. Bonferroni ignores that correlation and pays a conservative tax for it. A Pocock-style boundary, calibrated by simulation, uses the correlation directly and recovers some of that lost power. Benjamini-Hochberg doesn't apply here at all: it controls the false discovery rate across many separate hypotheses, and this is one hypothesis tested repeatedly, a family-wise error problem instead.

### Parameters deserve the same scrutiny as the hypothesis
The first version of the peeking simulation used round, invented numbers disconnected from the dataset. This version anchors the simulation to the real `retention_7` power calculation and states plainly that it's a hypothetical, since the dataset has no timestamp column to calibrate against for real.

## Stack

- Python, pandas, NumPy: data prep
- SciPy, statsmodels: z-tests, power analysis, Mann-Whitney U
- NumPy-vectorized Monte Carlo simulation for the peeking analysis (`src/peeking_sim.py`)
- Matplotlib: the FPR inflation chart
- Jupyter: main analysis notebook

## Setup

```bash
pip install -r requirements.txt
```

Run the full analysis:

```bash
jupyter nbconvert --to notebook --execute --inplace notebook.ipynb
```

Or open `notebook.ipynb` directly in Jupyter/VS Code and run all cells. `data/cookie_cats.csv` is included, no download step needed.

`src/peeking_sim.py` is importable on its own if you want to run the simulation with different parameters (baseline rate, daily sample size, number of looks, alpha):

```python
import sys; sys.path.insert(0, 'src')
import peeking_sim as ps

ps.simulate_false_positive_rates(baseline_rate=0.1902, daily_n_per_group=1800, n_days=14, n_sims=8000)
```

## Notes

- The peeking simulation runs under the **null hypothesis** by construction (both simulated arms use the same true rate). That's what makes the resulting false-positive rate meaningful. It's a separate, hypothetical simulation, not drawn from the real dataset, which has no timestamp column to calibrate against.
- The "corrected" boundary is a constant per-look z critical value calibrated by simulation (a simplified, Pocock-style approach), not a full alpha-spending function. It captures the core idea, that the correction needed grows with the number of looks, without implementing the more precise (and more complex) sequential-testing machinery used in production experimentation platforms.
- `charts/fpr_inflation.png` is regenerated by the notebook; `docs/index.html` is a static GitHub Pages summary of this README for browsing without cloning the repo.
