# 🌍 Climate Policy & Emissions Tracker

Compares countries' *stated* climate policy ambition (NDC commitments) against their *actual* CO2 emissions trends — surfacing the gap between climate promises and real-world action.

## 🔍 What it does

- Pulls historical CO2 emissions data for every country from [Our World in Data](https://github.com/owid/co2-data), including sector-level breakdown (coal, oil, gas, cement, flaring)
- Stores curated NDC / climate policy summaries for 54 countries spanning every major region and emissions profile
- Scores each country's policy "ambition" using NLP — combining sentiment analysis (TextBlob) with detection of strong commitment keywords (net-zero, legally committed, phase out, etc.)
- Layers a lightweight TF-IDF + Logistic Regression classifier on top, trained on the rule-based scores, to predict Low/Medium/High ambition tiers
- Visualizes a **Promise vs Action** scatter plot: ambition score vs actual emissions change (2013–2023), flagging countries that talk big but haven't cut emissions, and vice versa
- Lets users filter by region, toggle per-capita vs total emissions, view emissions-by-source breakdown, and paste in their own policy text to get an instant ambition score + predicted tier

## 🖥️ Live Dashboard

🔗 [Try it live](https://climate-policy-emissions-tracker-znus63m954bvcvegqgtpuv.streamlit.app)

## 🧠 Key insight

Sentiment/keyword-based NLP is a simplification — a country can *sound* ambitious in its official statements while its emissions data tells a different story. This gap is exactly what the scatter plot is designed to expose. It's also an honest limitation worth stating: this isn't policy analysis, it's a signal. The ML classifier is similarly a demo-scale model (bootstrapped from rule-based labels, not an external ground truth), not a production-grade tool.

## 🛠️ Tech stack

- **Python**, **pandas** — data processing
- **TextBlob**, keyword matching — lightweight NLP scoring
- **scikit-learn** — TF-IDF + Logistic Regression classifier
- **Streamlit** — interactive dashboard
- **Matplotlib** — charts

## 📁 Project structure
climate-policy-emissions-tracker/

├── data/ # Raw + processed datasets

├── src/

│ ├── fetch_emissions_data.py # Pulls CO2 + sector data from Our World in Data

│ ├── policy_data.py # Curated policy statements, regions, NLP ambition scoring


│ └── nlp_classifier.py # TF-IDF + Logistic Regression ambition tier classifier

├── app/

│ └── dashboard.py # Streamlit dashboard

├── notebooks/ # Exploratory analysis

└── requirements.txt

## 🚀 Running it locally

```bash
pip install -r requirements.txt
python src/fetch_emissions_data.py
python src/policy_data.py
streamlit run app/dashboard.py
```

## 📊 Data sources

- [Our World in Data — CO2 and Greenhouse Gas Emissions](https://github.com/owid/co2-data)
- Policy statements curated from publicly available NDC summaries and government climate announcements

## 🚧 Status / Future work

- Expand curated policy statements beyond 54 countries
- Improve the classifier with real labeled training data instead of bootstrapped labels
- Add historical (not just 2023) sector-level trend charts

## 👤 Author

**Vraj Upadhyay** — BTech Climate Change, Anant National University
📧 vraj.upadhyay2008@gmail.com
