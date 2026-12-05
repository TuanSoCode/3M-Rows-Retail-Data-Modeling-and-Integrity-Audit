# 🧪🕵️ Global Fashion Retail: Two-Stage Risk Screening

`pandas` · 🌲 `Isolation Forest` · 🏝️ `Gaussian Mixture` · 📅 monthly z-scores · ~3.49M transaction lines

> 🔬 **Think like a scientist.** This is a deliberate first pass. I knew its limits on day one, so the goal was never "catch the culprit". It was to build a screen whose **failure modes I understand**, then tighten it step by step. The data is **simulated practice data** (`ricgomes/global-fashion-retail-stores-dataset` on Kaggle), so every flag below is a **lead for a human to review, not a verdict about any store or person.**

## 🎯 TL;DR

- 🏪 **Stage 1: stores** — Isolation Forest on return × success features flags **store 10** (score −0.090, clearly apart from the rest).
- 🧑‍💼 **Stage 2: employees** — A Gaussian Mixture inside store 10 places **116 and 121** farthest from the crowd.
- 📅 **Stage 3: time check** — Monthly z-scores show **no sustained deviation**. One point touches z ≈ 2, which is weak evidence on its own.
- 🧭 **Honest reading** — A promising lead, not proof. Validation by statistics is the next step (see roadmap).
- 🔭 **Next** — Test the same screen on **real, publicly released fraud data** instead of simulated data.

## 🧭 Method: a funnel from coarse to fine

1. 🏪 **All stores (11)** → Stage 1 · Isolation Forest (*"where should I look first?"*)
2. 🚩 **Flagged store** *(a shortlist, nothing is deleted)* → Stage 2 · Gaussian Mixture (*"who looks different, and how?"*)
3. 🧑‍💼 **Employees of that store** → Stage 3 · Monthly z-score (*"is it a pattern over time, or a one-off?"*)
4. 👀 **Human review**

Each model sees **only a slice** of the picture (11 stores, nine employees, one store's months). That is why the lenses are **cross-checked against each other** instead of trusted alone.

> [!CAUTION]
> ## 🚨 Danger zone: currency
> **From the statistics and modelling step onward, the most dangerous mistake is forgetting to standardise by currency.**
>
> Amounts here are in CNY, USD and EUR, on very different scales (typical invoice quartiles: about 234–660 in CNY, 30–85 in USD, 27–77 in EUR). Feed raw amounts into a statistic or a model and the largest-scale currency dominates: stores get flagged for **being in CNY**, not for **behaving oddly**.
>
> 🧪 **Rule I follow:** turn amounts into a **z-score within each currency first**, then compare.
>
> ⚠️ Edge case: a currency with a single store (EUR here) has no spread to standardise against, so it cannot be compared fairly. This is one reason the result stays a lead, not a verdict.

## 🔁 v1 → v2: why cross-checking mattered

- **v1**
  - **Lens:** Looked at one dimension; **returns were not cross-checked against successful sales**
  - **Verdict:** Pointed at **store 2** alone
  - **Lesson:** A single lens can produce an **illusion**
- **v2**
  - **Lens:** **Returns × successes crossed** as features
  - **Verdict:** **Store 2 became the most typical store** (score 0.114); **store 10 is flagged**
  - **Lesson:** A second, independent view removed the false lead 🧹

> ⚠️ Honest caveat: v2 surviving a second lens is encouraging, but it is **not proof that v2 is right**. It only shows that v1's answer did not survive being checked.

## 🖼️ Figures

### 1️⃣ Stage 1: Isolation Forest scores by store
![Isolation Forest anomaly scores by]
<img width="989" height="490" alt="1000013379" src="https://github.com/user-attachments/assets/6be6297d-63d1-4b38-99c2-75b471949ade" />


- **How to read:** more negative = more isolated from the other stores. 🔴 red = flagged.
- **What it shows:** store 10 sits at **−0.090**. The gap to the next store (0.000) is the largest on the chart; the other gaps are 0.041 or smaller.
- **What it does not show:** the store at exactly 0.000 is the threshold itself (`contamination=0.1` places it there), so "one store flagged" is partly built into the setting. The title says "Top 10" but all 11 stores are plotted.
- **Hypothesis to test:** store 10 is the smallest store in its currency group, so size may be part of the signal. Re-running with **rates instead of totals** will tell whether it stays flagged. 🧪

### 2️⃣ Stage 2: GMM "Island Risk Map" for store 10
![GMM island risk map for store 10]
<img width="667" height="534" alt="1000013319" src="https://github.com/user-attachments/assets/7a1f722e-d9df-4523-b68d-b8ca25df2e21" />


- **How to read:** distance from the centre = how atypical an employee is within the store.
  - 🏝️ **Island (Islander):** the normal crowd. Five employees.
  - 🏖️ **Sand Beach (Fisherman):** different, but explainably so (busy counter, returns desk, long shifts). Two employees.
  - 🦈 **Ocean (Shark):** far from the crowd on several numbers at once. **116** and **121**.
- **Not every shark is bad.** Before concluding anything, identify the species: role, shift pattern, product mix, who approves refunds, whether each return matches a real sale.
- **What it does not show:** this is nine people and three forced clusters, so the rings are a *ranking device*, not a boundary of guilt.

### 3️⃣ Stage 3: monthly z-score against the store crowd
![Monthly z-score of employees 121 and 116 versus the store 10 crowd]
<img width="857" height="409" alt="1000013378" src="https://github.com/user-attachments/assets/17472b7b-688a-4567-b6f5-69974a3124ae" />


- **How to read:** 0 = same as the store average that month. The dashed red line is z = 2.
- **What it shows:**
  - **121** runs high from about April to August 2023 (z ≈ 1.6), then drifts back to normal and below.
  - **116** wanders around 0 and touches **z ≈ 2 only in the last month**.
  - Neither employee stays above the line.
- **Scientific reading:** with about two employees × ~27 months ≈ 54 points, roughly **one point at z ≥ 2 is expected from noise alone** (about 2.3% per point if z behaves like a standard normal). One touch is a reason to keep watching, not a conclusion. A permutation test with correction for multiple comparisons is the proper next check. 🧮

## 🧾 About the 173,048 "mismatching" rows

Every `Return` line (100%) fails the sale formula `Line_Total ≈ Unit_Price × Quantity × (1 − Discount)`, while sales fail 0%. That pattern usually means **the rule does not apply to that group**, not that the data is broken. Returns are negative (credits) and, in the sample rows I inspected, are credited at about **60% or 100%** of the listed price.

- 🧪 **Honest reading (simulated data):** the generator uses a separate rule for returns. It is noise from how the data was made. **No inference about any person.**
- 🎭 **"What if it were a real retailer":** refunds computed differently from sales would be a **control question for the owner** (system-calculated or typed by hand? linked to an original sale?). The people handling returns would become leads to review, never suspects convicted by a script.

## ⚠️ Known limits (by design) → how I will test them

1. **Each model sees a slice (11 stores, 9 employees): small *n*, no global view** → **Cross-lens agreement:** trust only what several independent lenses flag
2. **`contamination=0.1` forces a flag** → Rank by score gaps and top-k instead of a hard flag
3. **Totals mix size with behaviour** → Re-run on **rates** (return share, average ticket)
4. **Three forced clusters on nine people (over-parameterised)** → **BIC/AIC** model selection, bootstrap stability, simpler covariance
5. **No ground truth** → **Plant known anomalies** in a copy of the data and measure how often the screen finds them
6. **Funnel blind spot: employees outside the flagged store are never examined** → Run Stage 2 on **all** stores as a second opinion
7. **No significance testing** → **Permutation tests** + **false-discovery-rate** correction
8. **Only the first 3.5M rows read; 12,001 dropped duplicates not inspected** → Full data; inspect the duplicates
9. **Returns not linked to original sales; `Invoice_Total` not reconciled** → Rule-based cross-checks (return after sale? totals add up?)
10. **Mixed currencies are summed in the difference total** → Per-currency reporting (or an explicit FX table)

## 💾 Memory: honest status

- **After load, merge, dedupe:** 8,198 MB
- **After dropping description columns and down-casting:** 2,114.8 MB

The saving (~74%) mixes two effects, and long text columns are still heavy. Not optimised yet. 🧱

**Next time:** `usecols` and PyArrow-backed strings, dates as datetime, integer codes for invoice IDs, and DuckDB/Polars for the full file. Also `float64` (or integer cents) for money sums, and dtype checks so a future file cannot silently overflow a small integer type.

> [!IMPORTANT]
> ## 🔎 Next Step: Testing on Real-World Fraud Data
> **Next time, I will take this screen to real, publicly released fraud datasets** (published cases and open datasets with verified outcomes) to test whether it catches actual fraud, not just simulation patterns. Even on real data, model flags remain **leads for human investigation**, never automated verdicts.

## 🗺️ Roadmap: validation with maths and statistics 🧑‍🔬

1. 🧮 **Cross-validation by statistics:** permutation tests, bootstrap stability of the store ranking, false-discovery-rate correction.
2. 🔀 **Cross-lens agreement:** report only flags that several independent methods share.
3. 🧪 **Controlled experiments:** planted anomalies to measure recall and false alarms.
4. 🧠 **RAM redesign** for the full file.

**When?** I don't know yet. 🧑‍🔬 This is research, not a sprint: the order is set by what the evidence says is most uncertain, not by the calendar.

## ▶️ Reproduce & Dataset Credit

- **Dataset:** [Global Fashion Retail Stores Dataset](https://www.kaggle.com/datasets/ricgomes/global-fashion-retail-stores-dataset) by **ricgomes** on Kaggle (used strictly for educational and methodology-testing purposes).
- **Environment:** Python 3 · `pandas`, `numpy`, `scikit-learn`, `matplotlib`, `pyarrow`, `kagglehub` · run the notebook top to bottom on Colab (a high-RAM runtime helps). Figures are saved in `img/`.

## 📌 Disclaimer

Simulated data. Nothing here is evidence against any person or store.
