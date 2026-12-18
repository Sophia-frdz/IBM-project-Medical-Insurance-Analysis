# Medical Insurance: What Makes Premiums Expensive?

> **An interactive data story built with Python + vanilla HTML/CSS/JS**

An end-to-end exploratory data analysis project that investigates the factors driving medical insurance charges using the [Medical Cost Personal Dataset](https://www.kaggle.com/datasets/mirichoi0218/insurance) from Kaggle.

---

## 👩‍🎓 Student Details

| Field | Detail |
|---|---|
| **Name** | Sophia Fernandes |
| **Reg No** | 26250202 |
| **Branch** | MCA |
| **Year** | 1st Year |
| **College** | St. Aloysius College |
| **Date** | 19/12/2026 |

---

## 📊 Project Overview

This project explores what personal characteristics — smoking habits, age, BMI, number of children, gender, and region — most strongly influence annual medical insurance premiums. It applies Exploratory Data Analysis (EDA) and statistical correlation techniques to surface clear, evidence-backed patterns.

**Key finding:** Smoking alone explains **62% of charge variance** (r = 0.787), making it the single most dominant cost driver — far ahead of age (r = 0.298) and BMI (r = 0.198).

---

## 🗂️ Project Structure

```
ibmproject/
│
├── data.csv                  # Raw dataset (1,338 records, 7 columns)
│
├── quality_check.py          # Step 1 — Data quality audit (7 checks)
├── quality_report.json       # Output of quality_check.py
│
├── analyze.py                # Step 2 — EDA, statistics & chart generation
├── dist_charts.py            # Step 3 — Distribution charts per column
├── corr_charts.py            # Step 4 — Correlation scatter/box/violin charts
│
├── analysis_results.json     # Computed statistics exported as JSON
│
├── charts/                   # All generated chart PNGs (23 charts)
│   ├── charges_hist.png
│   ├── charges_smoker_box.png
│   ├── age_vs_charges.png
│   ├── bmi_vs_charges.png
│   ├── charges_by_region.png
│   ├── charges_by_children.png
│   ├── gender_pie.png
│   ├── corr_heatmap.png
│   └── ...
│
└── report.html               # Interactive data story (single HTML file)
```

---

## 📁 Dataset

| Property | Value |
|---|---|
| **Source** | Kaggle — Medical Cost Personal Dataset |
| **Link** | https://www.kaggle.com/datasets/mirichoi0218/insurance |
| **Raw rows** | 1,338 |
| **After cleaning** | 1,337 (1 duplicate removed) |
| **Columns** | 7 |
| **Missing values** | 0 |

### Column Dictionary

| Column | Type | Description |
|---|---|---|
| `age` | Numerical | Age of the primary policyholder (18–64) |
| `sex` | Categorical | Biological sex — male / female |
| `bmi` | Numerical | Body Mass Index (15.96–53.13) |
| `children` | Numerical | Number of dependents covered (0–5) |
| `smoker` | Categorical | Smoker status — yes / no |
| `region` | Categorical | US residential region (4 values) |
| `charges` | Target | Annual insurance cost in USD |

---

## 🚀 How to Run the Analysis

### Prerequisites

```bash
pip install pandas numpy matplotlib
```

### Steps

```bash
# 1. Run data quality audit
python quality_check.py

# 2. Generate main charts and statistics
python analyze.py

# 3. Generate distribution charts
python dist_charts.py

# 4. Generate correlation charts
python corr_charts.py

# 5. Open the report
# Simply open report.html in any modern browser — no server needed
```

---

## 📖 Report — 9 Chapters

The interactive `report.html` is a self-contained data story with a 3-panel layout (navigation sidebar, main content, info panel). It runs entirely in the browser — no backend, no dependencies.

| # | Chapter | Content |
|---|---|---|
| 1 | **About Data** | Dataset preview, column dictionary, KPI strip |
| 2 | **Data Cleaning** | 7 audit checks, before/after scorecard, duplicate detail |
| 3 | **Distribution** | Histogram + box plot for every column |
| 4 | **Correlation** | 8 scatter/box/violin charts, heatmap, ranking bar |
| 5 | **Demographics** | Age and gender analysis |
| 6 | **Geography** | Regional charge comparison |
| 7 | **Visualisations** | Gallery of 8 key charts |
| 8 | **KPIs** | 6 headline metrics, subgroup breakdown table, predictor strength bars |
| 9 | **Key Insights** | 6 evidence-backed business conclusions |

---

## 🤖 AI Assistant

The report includes a built-in **AI chat assistant** (bottom-right floating button ✎) powered by the [Groq API](https://console.groq.com).

**How to use:**
1. Get a free API key from [console.groq.com](https://console.groq.com)
2. Open `report.html` in a browser
3. Click the **✎** button (bottom-right)
4. Paste your Groq API key and click **Save**
5. Ask any question about the data or analysis

The assistant uses `llama3-8b-8192` and is primed with all dataset statistics, so answers are grounded in this specific project. Example questions:
- *"Why are smokers more expensive?"*
- *"Which region has the highest average charge?"*
- *"What does a correlation of 0.787 mean?"*
- *"Does having children increase insurance costs?"*

> **Note:** Your API key is used only in your browser and is never stored or sent anywhere except the Groq API endpoint.

---

## 📈 Key Findings

| Finding | Statistic |
|---|---|
| Smoking is the dominant cost driver | r = 0.787 · Smokers pay **3.8×** more ($32,050 vs $8,441 avg) |
| Age steadily increases charges | r = 0.298 · Moderate positive correlation |
| BMI compounds with smoking | r = 0.198 · High-BMI smokers form the extreme upper tier |
| Gender has minimal impact | r = 0.058 · Only 11% gap between male and female |
| Southeast region costs most | $14,735 avg · 19% above Southwest ($12,347) |
| 2–3 children peaks charges | $15,355 avg · Non-linear relationship |

---

## 🛠️ Tech Stack

| Layer | Technology |
|---|---|
| Data analysis | Python 3, pandas, NumPy |
| Visualisation | Matplotlib |
| Report UI | Vanilla HTML5 / CSS3 / JavaScript (no frameworks) |
| AI Assistant | Groq API · LLaMA 3 8B |

---

## 📄 License

This project is submitted as an academic assignment. The dataset is sourced from Kaggle under its original terms of use.
