# A/B Test Analysis + the Peeking Problem

Full statistical treatment of a mobile game A/B test — hypothesis, power calculation, two-proportion tests, guardrail metrics, and a simulation showing exactly how much checking results daily and stopping early inflates the false-positive rate.

Built to answer: *does moving a game's progression gate from level 30 to level 40 hurt retention — and how much would a team relying on "just peek at the dashboard daily" be fooling itself?*

![False-positive rate inflation from peeking](charts/fpr_inflation.png)

## What it does

Uses the public [Cookie Cats](https://www.kaggle.com/datasets/mursideyarkin/mobile-games-ab-testing-cookie-cats) dataset (~90K mobile game users, randomized to `gate_30` or `gate_40`):

1. **Framing** — primary metrics `retention_1` / `retention_7`, guardrail metric `sum_gamerounds`, defined before looking at results
2. **Power calculation** — required sample size for a 2pp minimum detectable effect, checked against actual N
3. **Two-proportion z-tests** with 95% CIs for both retention metrics
4. **Guardrail check** — Mann-Whitney U test on game rounds played (after flagging and excluding one extreme outlier)
5. **Peeking simulation** — thousands of simulated null-hypothesis trials, tested daily vs. once, with and without a corrected significance boundary

## Results

- **retention_1**: gate_30 44.8% vs. gate_40 44.2%, diff = 0.59pp, 95% CI [-0.06pp, 1.24pp], p = 0.074 — **not significant**
- **retention_7**: gate_30 19.0% vs. gate_40 18.2%, diff = 0.82pp, 95% CI [0.31pp, 1.33pp], p = 0.0016 — **significant**, gate_40 is worse
- **Guardrail** (`sum_gamerounds`, outlier-excluded): Mann-Whitney p = 0.051 — borderline, no strong evidence the gate change tanks engagement
- **Recommendation:** don't ship the gate_40 change — no next-day retention benefit, and a real hit to 7-day retention, which is the metric that actually reflects long-term player value
- **Power:** dataset is well above the ~9,742 users/arm required to detect a 2pp effect at 80% power — a null result on retention_1 is a real null, not an underpowered shrug
- **Peeking simulation** (14 simulated days, 8,000 trials, true null): testing once at a fixed horizon gives a 4.9% false-positive rate (as expected). Checking daily and stopping at the first p<0.05 inflates that to **22.6%** — roughly 4-5x the nominal rate. A simulation-calibrated constant significance boundary (Pocock-style) brings it back to 5.0%; a simpler Bonferroni correction (alpha / 14) over-corrects to 2.2%, trading some power for simplicity.

## What I learned

### The peeking problem is not a hypothetical
A team that checks a dashboard daily and ships the moment a metric turns green is running a test with a real false-positive rate several times higher than the "p < 0.05" on the screen implies. In this simulation, ~4-5x higher. The nominal alpha only holds if you commit to looking exactly once.

### A correction is cheap once you're already simulating
Bonferroni (alpha / number of looks) is a one-line fix and easy to defend, but it's conservative — it costs power (2.2% actual FPR against a 5% target, meaning it's also throwing away true positives). Since the peeking simulation is already running thousands of trials under the null, calibrating a single boundary by simulation (binary search for the z-value that produces exactly 5% FPR) is barely more code and less conservative. This is a simplified, constant-boundary version of what proper sequential-testing methods (alpha-spending functions, O'Brien-Fleming boundaries) do more precisely — worth knowing those exist for production use, but the simulation approach captures the core mechanism honestly.

### Guardrail metrics need the right test, not just any test
`sum_gamerounds` had one extreme outlier (a single user with 49,854 rounds — 15x the next-highest value) and a heavily right-skewed distribution even after removing it. A t-test on the mean would have been the wrong tool here; Mann-Whitney U (rank-based) is the honest choice, and it's a reminder that "run a stats test" is several decisions, not one — which test, which metric, has anyone actually looked at the distribution.

### retention_1 and retention_7 tell different stories
This is exactly why primary and guardrail metrics need to be picked *before* looking at results. retention_1 alone says "ship it." retention_7 — the metric that actually reflects whether players stick around — says don't. Choosing the metric after seeing which one is significant is p-hacking with extra steps.

## Stack

- Python, pandas, NumPy — data prep
- SciPy, statsmodels — z-tests, power analysis, Mann-Whitney U
- NumPy-vectorized Monte Carlo simulation for the peeking analysis (`src/peeking_sim.py`)
- Matplotlib — the FPR inflation chart
- Jupyter — main analysis notebook

## Setup

```bash
pip install -r requirements.txt
```

Run the full analysis:

```bash
jupyter nbconvert --to notebook --execute --inplace notebook.ipynb
```

Or open `notebook.ipynb` directly in Jupyter/VS Code and run all cells. `data/cookie_cats.csv` is included — no download step needed.

`src/peeking_sim.py` is importable on its own if you want to run the simulation with different parameters (baseline rate, daily sample size, number of looks, alpha):

```python
import sys; sys.path.insert(0, 'src')
import peeking_sim as ps

ps.simulate_false_positive_rates(baseline_rate=0.45, daily_n_per_group=300, n_days=14, n_sims=8000)
```

## Notes

- The peeking simulation runs under the **null hypothesis** by construction (both simulated arms use the same true rate) — that's what makes the resulting false-positive rate meaningful. It's a separate simulation from the real dataset's z-tests, which use the actual observed data.
- The "corrected" boundary is a constant per-look z critical value calibrated by simulation (a simplified, Pocock-style approach), not a full alpha-spending function. It captures the core idea — the correction needed grows with the number of looks — without implementing the more precise (and more complex) sequential-testing machinery used in production experimentation platforms.
- `charts/fpr_inflation.png` is regenerated by the notebook; `docs/index.html` is a static GitHub Pages summary of this README for browsing without cloning the repo.
