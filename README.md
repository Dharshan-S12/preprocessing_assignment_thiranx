# 🚢 Titanic Data Cleaning & Visualization Project

[![Python](https://img.shields.io/badge/Python-3.9%2B-blue?logo=python)](https://www.python.org/)
[![Pandas](https://img.shields.io/badge/Pandas-2.0-150458?logo=pandas)](https://pandas.pydata.org/)
[![Seaborn](https://img.shields.io/badge/Seaborn-0.12-4C72B0)](https://seaborn.pydata.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-FF4B4B?logo=streamlit)](https://streamlit.io/)
[![Plotly](https://img.shields.io/badge/Plotly-Interactive-3F4F75?logo=plotly)](https://plotly.com/)

> **A complete, production-quality data analysis portfolio project** demonstrating
> end-to-end data science workflow — from raw data cleaning to interactive dashboards.

---

## 📌 Project Overview

This project applies industry-standard data science practices to the famous **Titanic dataset**,
uncovering the hidden patterns behind who survived and why.

| Phase | Description |
|-------|-------------|
| 🔍 Inspection | Shape, dtypes, missing values, summary statistics |
| 🧹 Cleaning | Null handling, deduplication, outlier capping, type conversion |
| 📊 EDA | Statistical analysis across gender, class, age, family, port |
| 🎨 Visualisation | 8 professional dark-themed charts (16 sub-plots) |
| 💡 Insights | 6 data-backed business findings |
| 📋 Report | Auto-generated text summary report |
| 🖥️ Dashboard | Interactive Streamlit + Plotly dashboard with filters |

---

## 🗂️ Project Structure

```
titanic_project/
│
├── 📁 dataset/
│   └── titanic_cleaned.csv          # Exported cleaned dataset
│
├── 📁 notebooks/
│   └── titanic_analysis.py          # Full analysis pipeline
│
├── 📁 visuals/
│   ├── 01_overview_dashboard.png    # Histogram, bar, pie
│   ├── 02_survival_analysis.png     # Heatmap + grouped bar
│   ├── 03_boxplots.png              # Age & fare boxplots
│   ├── 04_correlation_heatmap.png   # Feature correlation matrix
│   ├── 05_scatter_age_vs_fare.png   # Scatter plot
│   ├── 06_countplots.png            # Age group & fare band
│   ├── 07_family_analysis.png       # Family size analysis
│   └── 08_embarkation_deck.png      # Port & deck breakdown
│
├── 📁 report/
│   └── summary_report.txt           # Auto-generated insights
│
├── 📁 dashboard/
│   └── app.py                       # Interactive Streamlit dashboard
│
├── README.md
└── requirements.txt
```

---

## 🛠️ Technologies Used

| Technology | Purpose |
|------------|---------|
| **Python 3.9+** | Core language |
| **Pandas** | Data loading, cleaning, transformation |
| **NumPy** | Numerical operations, outlier detection |
| **Matplotlib** | Static chart rendering |
| **Seaborn** | Statistical visualisations |
| **Plotly** | Interactive charts in dashboard |
| **Streamlit** | Interactive web dashboard |

---

## ⚙️ Installation

```bash
# 1. Clone the repository
git clone https://github.com/yourusername/titanic-analysis.git
cd titanic-analysis

# 2. Create a virtual environment (recommended)
python -m venv venv
source venv/bin/activate       # Linux/Mac
venv\Scripts\activate          # Windows

# 3. Install dependencies
pip install -r requirements.txt
```

---

## ▶️ How to Run

### Static Analysis + Charts

```bash
python notebooks/titanic_analysis.py
```

This will:
- Load and inspect the Titanic dataset
- Clean the data (missing values, outliers, types)
- Run EDA and print statistics to console
- Generate and save 8 professional charts to `visuals/`
- Export cleaned CSV to `dataset/`
- Write a summary report to `report/`

### Interactive Dashboard

```bash
streamlit run dashboard/app.py
```

Open your browser at **http://localhost:8501**

> **Dashboard features:** sidebar filters (gender, class, age range),
> KPI cards, 8 interactive Plotly charts, correlation matrix,
> insight boxes, and downloadable filtered CSV.

---

## 📊 Visualisations

| # | Chart | Type | Key Finding |
|---|-------|------|-------------|
| 1 | Overview Dashboard | Histogram + Bar + Pie | Dataset snapshot |
| 2 | Survival Analysis | Heatmap + Grouped Bar | Gender × Class survival |
| 3 | Distribution Boxplots | Boxplot × 2 | Age and fare spread |
| 4 | Correlation Matrix | Heatmap | Feature relationships |
| 5 | Age vs Fare | Scatter × 2 | Survival & class patterns |
| 6 | Passenger Segments | Countplot × 2 | Age group & fare band |
| 7 | Family Analysis | Bar + Pie | Family size survival |
| 8 | Embarkation & Deck | Horizontal bar + Bar | Port survival rates |

---

## 💡 Key Insights

1. **🚺 Gender Gap** — Female passengers survived at **74%** vs only **19%** for males
2. **🎫 Class Privilege** — 1st class: **63%** · 2nd class: **47%** · 3rd class: **24%**
3. **👧 Age Priority** — Children had elevated survival rates (evacuation priority)
4. **👨‍👩‍👧 Family Effect** — Small families (2–4 members) survived best; solo travellers struggled
5. **⛵ Port Bias** — Cherbourg passengers had higher survival due to 1st-class concentration
6. **💰 Fare Correlation** — Fare is the strongest numerical predictor of survival (r ≈ 0.26)

---

## 🧹 Data Cleaning Steps

| Issue | Strategy |
|-------|----------|
| `age` — 19% missing | Filled with class-wise median |
| `embarked` — 2 missing | Filled with mode (Southampton) |
| `deck` — 77% missing | Encoded as 'Unknown' category |
| `fare` outliers | IQR capping (upper fence) |
| Duplicate rows | Removed with `drop_duplicates()` |
| Derived features | `age_group`, `fare_band`, `family_size`, `is_alone` |

---

## 📁 Sample Outputs

```
Shape          : 891 rows × 15 columns
Survivors      : 342  (38.4 %)
Female survival: 74.2 %
Male survival  : 18.9 %
1st class      : 62.9 %
3rd class      : 24.2 %
```

---

## 🤝 Contributing

Pull requests welcome! For major changes, open an issue first.

---

## 📄 License

MIT © 2024 — Free to use for learning and portfolio purposes.

---

*Built with ❤️ as a Data Science Portfolio Project*
