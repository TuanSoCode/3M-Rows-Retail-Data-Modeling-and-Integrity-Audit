# 🧪🕵️ Global Fashion Retail: Two-Stage Risk Screening

`pandas` · 🌲 `Isolation Forest` · 🏝️ `Gaussian Mixture` · 📅 monthly z-scores · ~3.49M transaction lines

> 🔬 **Think like a scientist.** This is a deliberate first pass. I knew its limits on day one, so the goal was never "catch the culprit". It was to build a screen whose **failure modes I understand**, then tighten it step by step. The data is **simulated practice data** (public Kaggle dataset), so every flag below is a **lead for a human to review, not a verdict about any store or person.**

---

## 🎯 TL;DR

| | |
|---|---|
| 🏬 **Stage 1: stores** | Isolation Forest on return × success features flags **store 10** (score −0.090, clearly apart from the rest). |
| 🧑‍💼 **Stage 2: employees** | A Gaussian Mixture inside store 10 places **116 and 121** farthest from the crowd. |
| 📅 **Stage 3: time check** | Monthly z-scores show **no sustained deviation**. One point touches z ≈ 2, which is weak evidence on its own. |
| 🧭 **Honest reading** | A promising lead, not proof. Validation by statistics is the next step (see roadmap). |
| 🤦 **Blind spot** | A low-and-slow skim by one employee in an **unflagged** store is invisible to Stage 1. "Not flagged" is not "clean". |
| 🔭 **Next** | Test the same screen on **real, publicly released fraud data** instead of simulated data. |

---

## 🧭 Method: a funnel from coarse to fine

```
🏬 All stores (11)
   │  Stage 1 · Isolation Forest   "where should I look first?"
   ▼
🚩 Flagged store (a shortlist, nothing is deleted)
   │  Stage 2 · Gaussian Mixture   "who looks different, and how?"
   ▼
🧑‍💼 Employees of that store
   │  Stage 3 · Monthly z-score    "is it a pattern over time, or a one-off?"
   ▼
👀 Human review
```

Each model sees **only a slice** of the picture (11 stores, nine employees, one store's months). That is why the lenses are **cross-checked against each other** instead of trusted alone.

> [!WARNING]
> ## 🤦 Self-critique: the question this funnel cannot answer
> **What if the store is *not* flagged, but one clever employee skims a little at a time?**
>
> Honest answer: **Stage 1 (Isolation Forest) is blind to it.** The reasons, in order of importance:
>
> 1. 🔭 **Wrong level.** Isolation Forest compares *stores with each other*. A skim lives *inside* a store.
> 2. 🫧 **Dilution.** If one employee out of nine shifts their return share by δ, the store as a whole moves by only about δ / 9. It vanishes in the aggregate.
> 3. 🥷 **A careful skim is designed not to be an outlier.** Isolation Forest is built to isolate rare, extreme points. Low-and-slow theft is deliberately ordinary, and a person who adapts will stay under any fixed line (for example z = 2).
> 4. 📏 **Limited statistical power.** Rough numbers from store 10: one employee has about 22,000 transactions over about 27 months (around 800 a month). At a return share near 5%, noise is about **0.15 percentage points over the whole period (≈ 0.3 at 2σ)** and about **0.8 per month (≈ 1.5 at 2σ)**. A shift smaller than that cannot be told apart from chance with this setup. (Back-of-the-envelope estimates, not a full power analysis.)
>
> **Consequence:** "not flagged" does **not** mean "clean". The current result answers *"which store looks odd?"*, not *"is anyone stealing?"*.
>
> 🧪 **What I plan to test instead:**
> - Employee-level screening in **every** store, against peers in the same store and currency, using **rates, not totals**.
> - **Sequential tests** (for example CUSUM) that accumulate small, persistent drift instead of waiting for a single big deviation.
> - **Transaction-level rules:** a return with no matching sale, a refund that differs from the original price, refunds just under an approval limit, unusual timing. For small leaks, rules often beat ML.
> - **Power analysis plus planted skims:** state the smallest skim each method can detect, then insert simulated skims into a copy of the data and measure recall.
> - **A data limit to admit:** there is no cash-drawer or bank-deposit record here, so a skim that never touches a recorded transaction is invisible to *any* model on this table.

> [!CAUTION]
> ## 🚨 Danger zone: currency
> **From the statistics and modelling step onward, the most dangerous mistake is forgetting to standardise by currency.**
>
> Amounts here are in CNY, USD and EUR, on very different scales (typical invoice quartiles: about 234–660 in CNY, 30–85 in USD, 27–77 in EUR). Feed raw amounts into a statistic or a model and the largest-scale currency dominates: stores get flagged for **being in CNY**, not for **behaving oddly**.
>
> 🧪 **Rule I follow:** turn amounts into a **z-score within each currency first**, then compare.
>
> ⚠️ Edge case: a currency with a single store (EUR here) has no spread to standardise against, so it cannot be compared fairly. This is one reason the result stays a lead, not a verdict.

---

## 🔁 v1 → v2: why cross-checking mattered

| | v1 | v2 |
|---|---|---|
| Lens | Looked at one dimension; **returns were not cross-checked against successful sales** | **Returns × successes crossed** as features |
| Verdict | Pointed at **store 2** alone | **Store 2 became the most typical store** (score 0.114); **store 10 is flagged** |
| Lesson | A single lens can produce an **illusion** | A second, independent view removed the false lead 🧹 |

> ⚠️ Honest caveat: v2 surviving a second lens is encouraging, but it is **not proof that v2 is right**. It only shows that v1's answer did not survive being checked.

---

## 🖼️ Figures

### 1️⃣ Stage 1: Isolation Forest scores by store
<img width="989" height="490" alt="1000013379" src="https://github.com/user-attachments/assets/0ef12dfd-b298-42db-ab7f-bd35ae4162c3" />


- **How to read:** more negative = more isolated from the other stores. 🔴 red = flagged.
- **What it shows:** store 10 sits at **−0.090**. The gap to the next store (0.000) is the largest on the chart; the other gaps are 0.041 or smaller.
- **What it does not show:** the store at exactly 0.000 is the threshold itself (`contamination=0.1` places it there), so "one store flagged" is partly built into the setting. The title says "Top 10" but all 11 stores are plotted.
- **Hypothesis to test:** store 10 is the smallest store in its currency group, so size may be part of the signal. Re-running with **rates instead of totals** will tell whether it stays flagged. 🧪

### 2️⃣ Stage 2: GMM "Island Risk Map" for store 10
<img width="667" height="534" alt="1000013319" src="https://github.com/user-attachments/assets/1c07c4f8-20c4-4a76-8b09-272bb0fddd08" />


- **How to read:** distance from the centre = how atypical an employee is within the store.
  - 🏝️ **Island (Islander):** the normal crowd. Five employees.
  - 🏖️ **Sand Beach (Fisherman):** different, but explainably so (busy counter, returns desk, long shifts). Two employees.
  - 🦈 **Ocean (Shark):** far from the crowd on several numbers at once. **116** and **121**.
- **Not every shark is bad.** Before concluding anything, identify the species: role, shift pattern, product mix, who approves refunds, whether each return matches a real sale.
- **What it does not show:** this is nine people and three forced clusters, so the rings are a *ranking device*, not a boundary of guilt.

### 3️⃣ Stage 3: monthly z-score against the store crowd
<img width="857" height="409" alt="1000013378" src="https://github.com/user-attachments/assets/a9b4a9ae-5fd6-4d1b-91dc-fed9ef1ed92f" />


- **How to read:** 0 = same as the store average that month. The dashed red line is z = 2.
- **What it shows:**
  - **121** runs high from about April to August 2023 (z ≈ 1.6), then drifts back to normal and below.
  - **116** wanders around 0 and touches **z ≈ 2 only in the last month**.
  - Neither employee stays above the line.
- **Scientific reading:** with about two employees × ~27 months ≈ 54 points, roughly **one point at z ≥ 2 is expected from noise alone** (about 2.3% per point if z behaves like a standard normal). One touch is a reason to keep watching, not a conclusion. A permutation test with correction for multiple comparisons is the proper next check. 🧮

---

## 🧾 About the 173,048 "mismatching" rows

Every `Return` line (100%) fails the sale formula `Line_Total ≈ Unit_Price × Quantity × (1 − Discount)`, while sales fail 0%. That pattern usually means **the rule does not apply to that group**, not that the data is broken. Returns are negative (credits) and, in the sample rows I inspected, are credited at about **60% or 100%** of the listed price.

- 🧪 **Honest reading (simulated data):** the generator uses a separate rule for returns. It is noise from how the data was made. **No inference about any person.**
- 🎭 **"What if it were a real retailer":** refunds computed differently from sales would be a **control question for the owner** (system-calculated or typed by hand? linked to an original sale?). The people handling returns would become leads to review, never suspects convicted by a script.

---

## ⚠️ Known limits (by design) → how I will test them

| # | Limit | Planned test 🔬 |
|---|---|---|
| 1 | Each model sees a slice (11 stores, 9 employees): small *n*, no global view | **Cross-lens agreement:** trust only what several independent lenses flag |
| 2 | `contamination=0.1` forces a flag | Rank by score gaps and top-k instead of a hard flag |
| 3 | Totals mix size with behaviour | Re-run on **rates** (return share, average ticket) |
| 4 | Three forced clusters on nine people (over-parameterised) | **BIC/AIC** model selection, bootstrap stability, simpler covariance |
| 5 | No ground truth | **Plant known anomalies** in a copy of the data and measure how often the screen finds them |
| 6 | **Funnel blind spot:** employees outside the flagged store are never examined, so a low-and-slow skim in an unflagged store is invisible | Employee-level screening in **all** stores, CUSUM, transaction-level rules, power analysis |
| 7 | No significance testing | **Permutation tests** + **false-discovery-rate** correction |
| 8 | Only the first 3.5M rows read; 12,001 dropped duplicates not inspected | Full data; inspect the duplicates |
| 9 | Returns not linked to original sales; `Invoice_Total` not reconciled | Rule-based cross-checks (return after sale? totals add up?) |
| 10 | Mixed currencies are summed in the difference total | Per-currency reporting (or an explicit FX table) |

---

## 💾 Memory: honest status

| Step | RAM |
|---|---|
| After load, merge, dedupe | 8,198 MB |
| After dropping description columns **and** down-casting | 2,114.8 MB |

The saving (~74%) mixes two effects, and long text columns are still heavy. Not optimised yet. 🧱

**Next time:** `usecols` and PyArrow-backed strings, dates as datetime, integer codes for invoice IDs, and DuckDB/Polars for the full file. Also `float64` (or integer cents) for money sums, and dtype checks so a future file cannot silently overflow a small integer type.

---

## 📓 Lessons learned: a pre-flight checklist for the next project

I chose to document these lessons rather than rewrite the notebook now. A written self-critique is a result in itself, and it travels with the repo.

1. 🎯 **Name the threat before choosing the model.** "Which store looks odd?" and "is someone skimming?" are different questions that need different tools.
2. 🔭 **Match the unit of analysis to the threat.** A within-store behaviour cannot be found by comparing stores with each other.
3. 📏 **Estimate statistical power first.** If the smallest skim worth finding is below what the data can resolve, say so before running anything.
4. 💱 **Standardise currency before any statistic or model.** It is the most dangerous silent mistake.
5. 🔀 **Use more than one lens, and trust agreement over a single flag.** A one-dimensional view produced an illusion in v1.
6. 🧪 **Plant known anomalies** in a copy of the data to measure what the screen can and cannot find.
7. 📝 **Write the limits first.** Listing them early keeps a lead from being mistaken for a verdict.

## 🗺️ Roadmap: validation with maths and statistics 🧑‍🔬

> [!IMPORTANT]
> 🔎 **Next time I will look for real data to catch real fraud, mostly data that has already been made public** (published cases and open datasets), so the screen can be tested against outcomes that are actually known. Flags will still be leads for review, never accusations.

1. 🧮 **Cross-validation by statistics:** permutation tests, bootstrap stability of the store ranking, false-discovery-rate correction.
2. 🔀 **Cross-lens agreement:** report only flags that several independent methods share.
3. 🕵️ **Low-and-slow detection:** employee-level screening in every store, CUSUM for small persistent drift, transaction-level rules, and a power analysis that states the smallest detectable skim.
4. 🧪 **Controlled experiments:** planted anomalies and planted skims to measure recall and false alarms.
5. 🧠 **RAM redesign** for the full file.

**When?** I don't know yet. 🧑‍🔬 This is research, not a sprint: the order is set by what the evidence says is most uncertain, not by the calendar.

---

## ▶️ Reproduce

Python 3 · `pandas`, `numpy`, `scikit-learn`, `matplotlib`, `pyarrow`, `kagglehub` · run the notebook top to bottom on Colab (a high-RAM runtime helps). Figures are saved in `img/`.

## 📌 Disclaimer

Simulated data. Nothing here is evidence about real stores, employees or customers. Flags are statistical leads that need human review and business context before any conclusion.
