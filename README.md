# Is RWE on track for its 2030 coal exit?

Group project for **Climate Risks (IDSI 51003)**, Research and Emerging Topics. Role: **sustainability consultant**.
Team: Victor Henz, Edgar Gusching, Marius Rang, Ylias Guetari.

## Question

The lignite exit on 31 March 2030 is fixed by law. We test whether RWE's transition is credible as a business:
does its new wind + solar replace the output of the coal it closes (capacity-factor-adjusted **replacement ratio ≥ 1**),
and has RWE ever built at the pace this requires?

H0 (from our V0) is evaluated through two criteria set after the V0 feedback, before the final analysis:
* **C1:** P(ratio ≥ 1) ≥ 0.66 under the Current plan scenario;
* **C2:** pace needed ≤ RWE's best 3-year average pace; decisive basis = coverage-adjusted (GEM-visible and RWE-reported are bounds).

## Main results

| | Value |
|---|---|
| Coal to replace (equity, coal part, Eemshaven fixed, CF calibrated on RWE's official Scope 1, B = 0.92) | 7.9 GW → 32.1 TWh/yr |
| Ratio 2030, Track record (GEM-visible) | 0.34 [0.19–0.54] |
| Ratio 2030, **Current plan** (GEM-visible / coverage-adjusted) | **0.52** [0.31–0.73] / 0.58 |
| Ratio 2030, Full delivery (GEM-visible / coverage-adjusted) | 1.02 (P ≈ 0.55) / 1.22 (P ≈ 0.85) |
| Ratio, Germany + Netherlands pipeline only | 0.11 |
| Pace needed / implied by identifiable projects / RWE guidance 2026-31 | 2.23 / 1.17 / 3.17 GW/yr |
| Needed ÷ RWE best 3-year pace (coverage-adjusted, decisive / GEM-visible / RWE-reported) | 1.14 / 1.78 / 0.93 (C2 passes only if GEM coverage ≤ 56%) |
| Extra dated wind + solar needed for C1 (P ≥ 0.66), illustrative threshold | ≈ 6.3 GW by 2030 (≈ 1.3 GW/yr) |
| Norfolk Vanguard certain to be online (its FID of 11 Nov 2026 is already in the base case) / undated pipeline dated / both | 0.56 / 0.61 / 0.65 |
| Robustness: B_gen output calibration / track record excl. acquisitions / RWE EU wind vs NECP | 0.48 / 0.21 / ×1.42 vs ×1.95 |
| 2030 emission intensity vs SBTi target (0.159 tCO₂e/MWh, from RWE's published 0.55 in 2022) | 0.19–0.23, above target under our model assumptions (emission gap ≈ 7.5 Mt, Current plan) |
| Decarbonization levers: +6.3 GW dated wind + solar **and** gas run as backup (CF 0.30) | intensity ≈ 0.154, below target; ≈ 8.5 Mt CO₂ avoided per year |
| Gross carbon bill 2026–2030 (Current plan, law) | ≈ €18 bn at €82/t, ≈ €24 bn on a rising path to €150/t |

**Verdict:** on projects identifiable today H0 cannot be supported (C1 fails; C2 is not met at our central coverage estimate). In its V0 wording,
the build-rate part of H0 holds, and C1 is met if everything planned before 2030 is built. RWE's coal timeline is aligned with the
IEA NZE milestone; the replacement is not, on the projects visible today. A bridge table (cumulative and isolated effects) explains the move from
Lab 5 (1.10) to the current estimate. Offshore probabilities are anchored on UK CfD rounds 1-6 (15 of 17 commercial-scale winners went ahead; 5 of 7 since 2022) and LBNL
*Queued Up*; the five largest undated onshore/solar projects were checked by hand; the calibration is validated out of sample; an EU per-technology NECP benchmark complements the IEA test.

## Repo structure

```
main.py            <- single entry point: runs the whole analysis and rebuilds results/ and figures/
src/
  config.py           folders, assumptions, external figures (with sources) and colours
  data_processing.py  loading and cleaning GEM, ownership shares, RWE audit, coal units, history, pipeline + evidence
  model.py            sector view, calibration, replacement ratio, Monte Carlo, criteria C1/C2, benchmarks,
                      sensitivities, SBTi intensity and emission gap, carbon costs, firm capacity, levers
  visualization.py    every figure of the paper and of the slides
notebooks/   RWE_coal_exit_final_project.ipynb   <- the same analysis, step by step with explanations
data/        GEM Global Integrated Power Tracker, September 2026 V2 (xlsx) - a .pkl cache is created on first run
results/     tables exported by main.py / the notebook (used by the app and the website)
figures/     all figures of the paper (PNG, 200 dpi) and figures/slides/ for the presentation
app/         streamlit_app.py  - interactive dashboard + simulator
docs/        index.html        - static website (works on GitHub Pages: Settings -> Pages -> /docs)
paper/       final_report.pdf + final_presentation.pptx (final deliverables), main.tex (earlier LaTeX draft)
labs/        lab5.ipynb (uncertainty lab) + its figure
```

`main.py` and the notebook give exactly the same tables and figures.

## How to run

Dependencies: Python 3.10+ with numpy, pandas, scipy, matplotlib, openpyxl (plus jupyter, streamlit and plotly for the notebook and the app).
Input data: the GEM Excel file in `data/` (already in the repo).

```bash
pip install -r requirements.txt
python main.py                                                   # whole analysis, about a minute the first time
streamlit run app/streamlit_app.py                              # dashboard on http://localhost:8501
jupyter notebook notebooks/RWE_coal_exit_final_project.ipynb   # optional: the step-by-step version
```

## Data and license

Global Energy Monitor, *Global Integrated Power Tracker*, September 2026 V2, licensed **CC BY 4.0**
(https://globalenergymonitor.org/projects/global-integrated-power-tracker/).
External figures (RWE press releases and reports, SBTi, IEA Renewables 2025, EU ETS price, offshore project status) are cited
in the notebook next to where they are used. Known limits: GEM sees about 64% of RWE's wind + solar, and only about a third of RWE's
pipeline capacity has a start year.

## Use of AI tools

We used an AI assistant (Claude, Anthropic) to help write and debug code, draft parts of the text, build the app and website, and to critique our methodology during revisions
(several design choices, such as the homogeneous bases, criteria C1/C2, the bridge, the out-of-sample check and the reference classes, were revised after AI-generated critiques).
All modelling choices, sources and results were checked by the team.
