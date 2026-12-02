# Auditable pre-deployment pipeline for AI-based risk stratification

Reproducible code for an auditable, **pre-deployment** informatics pipeline that manages the
model-risk, interpretability, and information-governance exposures of AI-based risk stratification,
and that measures the **distributional incidence** of risk-based prioritisation. The work is
demonstrated on diabetes risk classification using the Korea National Health and Nutrition
Examination Survey (KNHANES, 2020–2024).

> **Anonymised for review.** Author, affiliation, and target-journal identifiers have been removed.
> A full citation (authors, venue, year, DOI) will be added on acceptance. Please do not add
> identifying information to this repository until the process is complete.

---

## What this repository does

Starting from the raw KNHANES survey waves, the notebooks build a sex-stratified diabetes-risk
classifier and subject it to a six-stage **pre-deployment audit**: calibration, decision-curve and
lift analysis, counterfactual recourse, subgroup performance, out-of-time validation, and boundary
stability. On top of the audit, the `analysis/` scripts quantify how the resulting prioritisation
is distributed across household-income strata, including formal group-fairness metrics
(false-positive and false-negative rate parity, equalised odds), subgroup reliability, a
missing-data analysis, and a survey-weighted robustness check. Each pipeline stage is mapped to the
EU and Korean personal-information and AI-governance obligations it helps address. A person-facing
component (LLM-generated consultation guides screened by an LLM-as-a-Judge) is included as an
exploratory extension and is confined to the supplementary notebooks (10–12); it was not reviewed
by clinicians or patients and is not treated as a validated artefact.

## Key findings (reproduced by the notebooks and scripts)

- **Sample:** n = 23,104 complete-case adults (9,999 male / 13,105 female); diabetes prevalence
  19.1% / 13.5%. Of 29,347 adults, 21.3% were removed by listwise deletion.
- **Classifier:** sex-stratified XGBoost, test AUC **0.772 (male)** and **0.821 (female)**; no
  statistically significant AUC difference from other tree ensembles (DeLong), superior to SVM.
  Models are already well calibrated (ECE ≈ 0.01) and stable out of time.
- **Priority segment (cumulative lift ≥ 2):** top 25% (male) / top 40% (female) of predicted risk,
  concentrating 51–82% of realised cases.
- **Distributional incidence:** the lowest-income quartile is placed in the priority segment
  2.95–3.75 times as often as the highest (gaps of 30–55 percentage points), tracking higher
  observed prevalence, while being classified least accurately.
- **Formal fairness (`analysis/compute_fairness.py`):** equalised odds is clearly violated by
  income. The false-positive rate gap (lowest minus highest quartile) is **+0.28 (male)** and
  **+0.53 (female)**; subgroup AUC confidence intervals do not overlap (male 0.696 vs 0.801; female
  0.700 vs 0.844). Calibration, by contrast, holds within every quartile (subgroup ECE 0.013–0.028
  male, 0.006–0.017 female), locating the disparity in error rates and discrimination, not in
  miscalibration. These error-rate gaps are read against the fixed top-k operating rule, not as the
  model unfairly over-flagging the poor.
- **Missingness (`analysis/missingness.py`):** listwise deletion is patterned by income — drop rate
  25.8% (lowest quartile) vs 20.0% (highest), relative risk 1.29 — so the complete-case sample
  *understates* the low-income concentration, making the reported disparities conservative.
- **Survey weights (`analysis/weighted_prev.py`):** applying the KNHANES interview-and-examination
  weights lowers absolute prevalence (15.6% male / 11.1% female) but leaves the income gradient
  essentially unchanged (22.3% lowest vs 9.9% highest quartile, a 2.3-fold ratio either way), so the
  distributional findings are not an artefact of the unweighted design.
- **Counterfactuals:** DiCE supplies the concrete numeric recourse targets that SHAP does not
  provide in any case (SHAP's top feature is the immutable variable *age* in 100% of cases;
  feature-set overlap Jaccard = 0.115). Enforcing coupled anthropometric coherence roughly halves
  achievable risk reductions: feasibility, not specificity, is the binding limitation.
- **Honest negative result:** under a feasibility-aware rubric, the exploratory LLM guides are *not*
  more actionable than feature-attribution baselines (actionability ≈ 1.9/5 for both; paired
  t-tests non-significant). Judges differ from the generator (gpt-4o-mini generator; gpt-5.4-mini
  and gpt-5.4 judges), removing same-model self-evaluation, though all three are from one vendor.

## Pipeline

| # | Notebook | Runs | Output |
|---|----------|------|--------|
| 01 | `01_data_preparation.ipynb` | local/cloud | analytic dataset, prevalence table |
| 02 | `02_eda_sample_characteristics.ipynb` | local/cloud | baseline table, prevalence-by-age figure |
| 03 | `03_model_training_and_selection.ipynb` | local/cloud | models, 7-algorithm comparison, DeLong tests |
| 04 | `04_calibration.ipynb` | local/cloud | calibrated scores, calibration figure |
| 05 | `05_decision_curve_and_lift.ipynb` | local/cloud | DCA/lift figures, priority segment |
| 06 | `06_counterfactual_dice.ipynb` | local/cloud | representative cases, CF distribution |
| 07 | `07_shap_vs_dice.ipynb` | local/cloud | SHAP vs DiCE comparison, eval cases |
| 08 | `08_robustness_inter_model_consistency.ipynb` | local/cloud | inter-model consistency |
| 09 | `09_cost_benefit_and_monte_carlo.ipynb` | local/cloud | legacy actuarial analysis (not used in the manuscript) |
| 10 | `10_llm_guide_generation.ipynb` | **local (API key)** | `results/llm/guides.jsonl` (exploratory) |
| 11 | `11_llm_judge_evaluation.ipynb` | **local (API key)** | `results/llm/judge_scores.csv` (exploratory) |
| 12 | `12_quality_analysis.ipynb` | after 10–11 | guide-quality tables & figure (exploratory) |

Notebooks 01–08 require no API key and reproduce the quantitative modelling results. The
distributional-equity, fairness, missingness and survey-weight analyses reported in the manuscript
are in `analysis/` (see below) and also need no API key. Notebook 09 is a legacy cost–benefit /
Monte-Carlo analysis retained for completeness but **not part of the manuscript**. Notebooks 10–12
are the exploratory LLM component. Each notebook is a single, self-contained code cell with a fixed
seed (`random_state = 42`).

## Analysis scripts (manuscript Section 3.5, Data, Limitations)

Run these from inside the `analysis/` directory after notebooks 01–05 have produced the scored
datasets (`data/scored_male.parquet`, `data/scored_female.parquet`):

```bash
cd analysis
python compute_fairness.py        # FPR/FNR/TPR + subgroup AUC with bootstrap 95% CIs, by income
python make_fairness_outputs.py   # reliability-by-income figure + fairness table rows
python ece_by_income.py           # subgroup Expected Calibration Error by income
python missingness.py             # income distribution of dropped (listwise-deleted) records
python weighted_prev.py           # survey-weighted prevalence (needs raw .sas7bdat waves)
```

`compute_fairness.py`, `ece_by_income.py` and `make_fairness_outputs.py` re-aggregate the authors'
own out-of-fold predictions (no re-modelling). `missingness.py` and `weighted_prev.py` reproduce the
listwise deletion from the raw KNHANES waves and therefore require the `.sas7bdat` files in `data/`.

## Repository structure

```
.
├── data/                      # KNHANES .sas7bdat waves + derived artifacts (parquet/csv)
├── notebooks/                 # 01–12, one self-contained cell each
├── analysis/                  # distributional-equity, fairness, missingness, weight scripts
├── results/
│   ├── figures/               # grayscale PNG + PDF (incl. fig_reliability_by_income.png)
│   ├── tables/                # CSV tables (incl. fairness_by_income.csv, equalized_odds_gaps.csv)
│   └── llm/                   # guides + judge scores (generated locally by 10–11)
├── models/                    # trained XGBoost models (generated by 03–04)
├── requirements.txt
└── .gitignore
```

## Data access and definitions

KNHANES microdata are publicly available from the Korea Disease Control and Prevention Agency
(KDCA) at <https://knhanes.kdca.go.kr> under an open-data licence. The wave files
`hn20_all.sas7bdat` … `hn24_all.sas7bdat` are included in `data/` in this archive for
reproducibility; if you clone a public mirror that omits them, download them from the KDCA portal
and place them in `data/` before running `01_data_preparation.ipynb`. They are governed by the KDCA
open-data licence, not by this repository's code licence.

**Outcome.** Diabetes = any of: HbA1c ≥ 6.5%, fasting plasma glucose ≥ 126 mg/dL, physician
diagnosis, glucose-lowering medication/insulin, or the KNHANES HbA1c-based diabetes status.
**Predictors (16):** anthropometric (BMI, waist circumference, weight, height), dietary (energy,
carbohydrate, sugar, cholesterol), lifestyle (current smoking, monthly alcohol, aerobic-activity
guideline), and socioeconomic/behavioural (breakfast frequency, education, household income,
self-rated health). The full dictionary with DiCE actionability tiers is written to
`results/tables/predictor_dictionary.csv`.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter lab                     # run notebooks 01 → 08 in order; then analysis/ scripts
```

The exploratory LLM steps (notebooks 10–11) call the OpenAI API and are run locally with your own
key, set in a `.env` file; they are not needed to reproduce the manuscript's quantitative or
equity results.

## Figures

Figures are generated in grayscale and saved as both `.png` and `.pdf` without embedded titles or
captions, for direct inclusion in the manuscript.

## Declaration of generative AI

A large language model was used solely for AI-assisted copy-editing of author-written text
(grammar, spelling, readability). It was not used to generate research reasoning, analyse data, or
create content. The authors take full responsibility for all content. (See the manuscript's
corresponding declaration.)

## Citation

> Anonymised for review. A full citation will be added here on acceptance.

## License

Code released under the MIT License (see `LICENSE`). KNHANES data are governed by the KDCA
open-data licence and are not covered by this repository's code licence.
