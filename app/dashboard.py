"""
Streamlit dashboard comparing countries' emissions trajectories
against their stated climate policy ambition scores.
"""

import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), "..", "src"))
from policy_data import score_ambition, calculate_emissions_trend
from nlp_classifier import train_classifier, predict_tier

st.set_page_config(page_title="Climate Policy & Emissions Tracker", layout="wide")

st.title("🌍 Climate Policy & Emissions Tracker")
st.caption("Comparing stated climate policy ambition against actual emissions trends")


@st.cache_data
def load_data():
    emissions = pd.read_csv("data/emissions_raw.csv")
    ambition = pd.read_csv("data/policy_ambition_scores.csv")
    return emissions, ambition


@st.cache_resource
def load_classifier():
    model, vectorizer, _ = train_classifier()
    return model, vectorizer


emissions_df, ambition_df = load_data()
clf_model, clf_vectorizer = load_classifier()

# ---------------------------------------------------------
# Sidebar: region filter
# ---------------------------------------------------------
st.sidebar.header("Filters")
all_regions = sorted(ambition_df["region"].unique().tolist())
selected_regions = st.sidebar.multiselect(
    "Filter by region", options=all_regions, default=all_regions
)

filtered_ambition = ambition_df[ambition_df["region"].isin(selected_regions)]

available_countries = filtered_ambition["iso_code"].tolist()
country_names = (
    emissions_df[emissions_df["iso_code"].isin(available_countries)]
    [["country", "iso_code"]]
    .drop_duplicates()
    .set_index("iso_code")["country"]
    .to_dict()
)

# ---------------------------------------------------------
# Country selector + per-capita toggle
# ---------------------------------------------------------
col_select, col_toggle = st.columns([3, 1])
with col_select:
    selected_iso = st.selectbox(
        "Select a country",
        options=available_countries,
        format_func=lambda code: country_names.get(code, code),
    )
with col_toggle:
    show_per_capita = st.toggle("Per-capita view", value=False)

col1, col2 = st.columns([2, 1])

with col1:
    metric_col = "co2_per_capita" if show_per_capita else "co2"
    metric_label = "CO2 per capita (tonnes)" if show_per_capita else "CO2 emissions (million tonnes)"

    st.subheader(f"Emissions Over Time — {country_names.get(selected_iso, selected_iso)}")
    country_data = emissions_df[
        (emissions_df["iso_code"] == selected_iso) & (emissions_df["year"] >= 1990)
    ].sort_values("year")

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(country_data["year"], country_data[metric_col], color="#e63946", linewidth=2)
    ax.set_xlabel("Year")
    ax.set_ylabel(metric_label)
    ax.grid(alpha=0.3)
    st.pyplot(fig)

with col2:
    st.subheader("Policy Ambition")
    score = filtered_ambition.loc[filtered_ambition["iso_code"] == selected_iso, "ambition_score"].values[0]
    st.metric("Ambition Score (0-10)", score)

    statement = ambition_df.loc[ambition_df["iso_code"] == selected_iso, "policy_statement"].values[0]
    tier = predict_tier(statement, clf_model, clf_vectorizer)
    st.metric("ML-Predicted Tier", tier)

    trend = calculate_emissions_trend(emissions_df, selected_iso)
    if trend is not None:
        st.metric("Emissions change (2013-2023)", f"{trend}%", delta=f"{trend}%", delta_color="inverse")
    else:
        st.write("Emissions trend data unavailable for this country.")

st.divider()

# ---------------------------------------------------------
# Sector breakdown
# ---------------------------------------------------------
st.subheader(f"Emissions by Source — {country_names.get(selected_iso, selected_iso)}")

latest_year_data = emissions_df[
    (emissions_df["iso_code"] == selected_iso) & (emissions_df["year"] == 2023)
]

if not latest_year_data.empty:
    sector_cols = {
        "coal_co2": "Coal", "oil_co2": "Oil", "gas_co2": "Gas",
        "cement_co2": "Cement", "flaring_co2": "Flaring",
    }
    sector_values = {
        label: latest_year_data[col].values[0]
        for col, label in sector_cols.items()
        if not pd.isna(latest_year_data[col].values[0])
    }

    if sector_values:
        total = sum(sector_values.values())
        labels = list(sector_values.keys())
        values = list(sector_values.values())
        pct = [v / total * 100 for v in values]

        fig3, ax3 = plt.subplots(figsize=(7, 3.5))
        colors = ["#264653", "#2a9d8f", "#e9c46a", "#f4a261", "#e76f51"]
        ax3.barh(labels, pct, color=colors[:len(labels)])
        for i, p in enumerate(pct):
            ax3.text(p + 1, i, f"{p:.1f}%", va="center", fontsize=9)
        ax3.set_xlabel("Share of total emissions (%)")
        ax3.set_xlim(0, max(pct) + 15)
        ax3.invert_yaxis()
        ax3.grid(axis="x", alpha=0.3)
        st.pyplot(fig3)
    else:
        st.write("Sector breakdown unavailable for this country.")
else:
    st.write("No 2023 data available for this country.")

st.divider()

# ---------------------------------------------------------
# Ambition score comparison (filtered by region)
# ---------------------------------------------------------
st.subheader("Ambition Score Comparison")
st.bar_chart(filtered_ambition.set_index("iso_code")["ambition_score"])

st.divider()

# ---------------------------------------------------------
# Promise vs Action scatter plot
# ---------------------------------------------------------
st.subheader("Promise vs Action: Ambition Score vs Emissions Trend")
st.caption("Bottom-right = big promises, emissions still rising. Top-left = quiet but cutting emissions.")

scatter_rows = []
for _, row in filtered_ambition.iterrows():
    trend = calculate_emissions_trend(emissions_df, row["iso_code"])
    if trend is not None:
        scatter_rows.append({
            "iso_code": row["iso_code"],
            "ambition_score": row["ambition_score"],
            "emissions_trend_pct": trend,
        })

scatter_df = pd.DataFrame(scatter_rows)

if not scatter_df.empty:
    fig2, ax2 = plt.subplots(figsize=(9, 5))
    ax2.scatter(scatter_df["ambition_score"], scatter_df["emissions_trend_pct"],
                color="#2a9d8f", s=80, alpha=0.8)
    for _, r in scatter_df.iterrows():
        ax2.annotate(r["iso_code"], (r["ambition_score"], r["emissions_trend_pct"]),
                     fontsize=8, xytext=(4, 4), textcoords="offset points")
    ax2.axhline(0, color="gray", linewidth=0.8, linestyle="--")
    ax2.set_xlabel("Ambition Score (0-10)")
    ax2.set_ylabel("Emissions change 2013-2023 (%)")
    ax2.grid(alpha=0.3)
    st.pyplot(fig2)
else:
    st.write("Not enough data to plot for the selected regions.")

st.divider()

# ---------------------------------------------------------
# Live ambition scorer for custom text
# ---------------------------------------------------------
st.subheader("Try It: Score Your Own Policy Statement")
custom_text = st.text_area(
    "Paste any climate policy statement or NDC excerpt:",
    placeholder="e.g. Our country commits to net-zero emissions by 2050...",
)

if custom_text.strip():
    custom_score = score_ambition(custom_text)
    custom_tier = predict_tier(custom_text, clf_model, clf_vectorizer)
    col_a, col_b = st.columns(2)
    col_a.metric("Ambition Score", custom_score)
    col_b.metric("ML-Predicted Tier", custom_tier)
    st.caption("Score combines sentiment tone with detection of strong commitment keywords. Tier is predicted by a lightweight classifier trained on the existing country dataset.")