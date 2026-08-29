"""
Stores curated climate policy statements per country (NDC summaries),
scores their ambition level using simple keyword + sentiment analysis,
and provides helpers to compare ambition against actual emissions trends.
"""

import pandas as pd
from textblob import TextBlob

# Curated policy statements — expand this list over time.
# Source these from official NDC summaries / government climate announcements.
POLICY_STATEMENTS = {
    "USA": "The United States aims to achieve net-zero emissions economy-wide by no later than 2050, with a target to cut emissions 50-52% below 2005 levels by 2030.",
    "IND": "India aims to reduce the emissions intensity of its GDP by 45% by 2030 from 2005 levels, and achieve net-zero emissions by 2070.",
    "CHN": "China aims to peak carbon emissions before 2030 and achieve carbon neutrality before 2060.",
    "DEU": "Germany aims for climate neutrality by 2045, with a target to cut emissions by at least 65% by 2030 compared to 1990 levels.",
    "GBR": "The United Kingdom is legally committed to net-zero emissions by 2050, with an interim target of a 68% reduction by 2030.",
    "BRA": "Brazil aims to reduce emissions by 50% by 2030 compared to 2005 levels and reach climate neutrality by 2050.",
    "JPN": "Japan aims to achieve carbon neutrality by 2050, with an interim target of a 46% reduction in emissions by 2030 from 2013 levels.",
    "RUS": "Russia aims to achieve carbon neutrality by 2060, with emissions targets that allow continued growth before long-term reduction.",
    "AUS": "Australia has legislated a target of net-zero emissions by 2050, with a 43% reduction below 2005 levels by 2030.",
    "CAN": "Canada is legally committed to net-zero emissions by 2050, with an interim target to cut emissions 40-45% below 2005 levels by 2030.",
    "ZAF": "South Africa aims to peak emissions between 2020 and 2025, plateau, then decline towards a net-zero target by 2050.",
    "IDN": "Indonesia aims to achieve net-zero emissions by 2060 or sooner, with an unconditional target to reduce emissions by 31.89% by 2030.",
    "SAU": "Saudi Arabia aims to achieve net-zero emissions by 2060 through its circular carbon economy approach, while maintaining oil exports.",
    "BGD": "Bangladesh, among the most climate-vulnerable nations, aims to reduce emissions by 21.85% by 2030 conditional on international support.",
    "MDV": "The Maldives, an island nation highly vulnerable to sea-level rise, aims to achieve net-zero emissions by 2030, one of the most ambitious targets globally.",
    "FRA": "France aims for carbon neutrality by 2050, with a binding EU-aligned target of at least 55% emissions reduction by 2030 from 1990 levels.",
    "ITA": "Italy is bound by EU climate law to reach net-zero by 2050, targeting a 55% emissions cut by 2030 compared to 1990 levels.",
    "ESP": "Spain aims for climate neutrality by 2050, with an interim target to cut emissions by 23% by 2030 compared to 1990 levels.",
    "MEX": "Mexico aims to reduce emissions by 35% by 2030 compared to a business-as-usual scenario, with a longer-term net-zero ambition.",
    "ARG": "Argentina aims to not exceed 349 million tonnes of CO2 equivalent by 2030, without a firm net-zero target date set.",
    "NGA": "Nigeria aims to achieve net-zero emissions by 2060, with a conditional 47% emissions reduction target by 2030.",
    "EGY": "Egypt aims to reduce emissions intensity across key sectors, without a firm economy-wide net-zero target date set.",
    "TUR": "Turkey aims to achieve net-zero emissions by 2053, with peak emissions targeted before 2038.",
    "KOR": "South Korea is legally committed to carbon neutrality by 2050, with a target to cut emissions 40% below 2018 levels by 2030.",
    "VNM": "Vietnam aims to achieve net-zero emissions by 2050, with support from international climate finance partnerships.",
    "PAK": "Pakistan, highly vulnerable to climate impacts, aims to reduce emissions by 50% by 2030, largely conditional on international funding.",
    "KEN": "Kenya aims to reduce emissions by 32% by 2030 compared to business-as-usual, with strong reliance on renewable energy expansion.",
    "NLD": "The Netherlands is bound by EU climate law to reach net-zero by 2050, with a national target of 55% reduction by 2030.",
    "POL": "Poland remains heavily reliant on coal, with EU-aligned targets but domestic resistance to faster phase-out timelines.",
    "NOR": "Norway aims to become a low-emission society by 2050, with an ambitious target to cut emissions by 55% by 2030 from 1990 levels.",
    "ETH": "Ethiopia aims to build a green, climate-resilient economy, targeting net-zero emissions by 2050 conditional on international support.",
    "PHL": "The Philippines, highly exposed to typhoons and sea-level rise, aims to reduce emissions by 75% by 2030, mostly conditional on climate finance.",
    "THA": "Thailand aims to achieve carbon neutrality by 2050 and net-zero greenhouse gas emissions by 2065.",
    "SWE": "Sweden aims to achieve net-zero emissions by 2045, five years ahead of the EU-wide 2050 target, with strong renewable energy reliance.",
    "UKR": "Ukraine aims to reduce emissions by 65% by 2030 compared to 1990 levels, though the war has disrupted implementation.",
    "IRN": "Iran has not submitted binding net-zero commitments, with climate action largely conditional on sanctions relief.",
    "IRQ": "Iraq aims to reduce emissions by 1-2% unconditionally and up to 15% with international support by 2030.",
    "ARE": "The United Arab Emirates aims to achieve net-zero emissions by 2050, becoming the first Gulf state to set such a target.",
    "QAT": "Qatar aims to reduce emissions by 25% by 2030, largely through carbon capture in its LNG operations.",
    "ISR": "Israel aims to reduce emissions by 27% by 2030 compared to 2015 levels, with a longer-term net-zero target by 2050.",
    "MYS": "Malaysia aims to achieve net-zero emissions as early as 2050, conditional on access to international climate finance.",
    "SGP": "Singapore aims to achieve net-zero emissions by 2050, with a carbon tax as a central policy tool.",
    "NZL": "New Zealand is legally committed to net-zero emissions by 2050 for all gases except biogenic methane.",
    "CHL": "Chile aims to achieve carbon neutrality by 2050, with a legally binding framework climate law.",
    "COL": "Colombia aims to reduce emissions by 51% by 2030 compared to a business-as-usual scenario.",
    "PER": "Peru aims to reduce emissions by 40% by 2030, partly conditional on international financial support.",
    "MAR": "Morocco aims to reduce emissions by 45.5% by 2030, with strong investment in solar and wind capacity.",
    "DZA": "Algeria aims to reduce emissions by 7% unconditionally and up to 22% with international support by 2030.",
    "GHA": "Ghana aims to reduce emissions by 64% by 2030 compared to business-as-usual, mostly conditional on climate finance.",
    "TZA": "Tanzania aims to reduce emissions economy-wide by 10-20% by 2030 compared to business-as-usual levels.",
    "UGA": "Uganda aims to reduce emissions by 24.7% by 2030, focused on energy, forestry, and agriculture sectors.",
    "MMR": "Myanmar aims to reduce emissions conditionally by up to 24.7% by 2030, dependent on international support.",
    "LKA": "Sri Lanka aims to reduce emissions by 14.5% by 2030, with a longer-term carbon neutrality target by 2050.",
    "NPL": "Nepal aims to achieve net-zero emissions by 2045, ahead of most global targets, citing acute Himalayan climate vulnerability.",
    "KAZ": "Kazakhstan aims to achieve carbon neutrality by 2060, while remaining a major fossil fuel exporter.",
}

# Region grouping — used for dashboard filtering
REGIONS = {
    "USA": "North America", "CAN": "North America", "MEX": "North America",
    "BRA": "South America", "ARG": "South America", "CHL": "South America",
    "COL": "South America", "PER": "South America",
    "DEU": "Europe", "GBR": "Europe", "FRA": "Europe", "ITA": "Europe",
    "ESP": "Europe", "NLD": "Europe", "POL": "Europe", "NOR": "Europe", "SWE": "Europe",
    "RUS": "Europe", "UKR": "Europe",
    "IND": "Asia", "CHN": "Asia", "JPN": "Asia", "IDN": "Asia", "BGD": "Asia",
    "MDV": "Asia", "KOR": "Asia", "VNM": "Asia", "PAK": "Asia", "PHL": "Asia", "THA": "Asia",
    "MYS": "Asia", "SGP": "Asia", "MMR": "Asia", "LKA": "Asia", "NPL": "Asia", "KAZ": "Asia",
    "SAU": "Middle East", "TUR": "Middle East", "EGY": "Middle East",
    "IRN": "Middle East", "IRQ": "Middle East", "ARE": "Middle East",
    "QAT": "Middle East", "ISR": "Middle East",
    "ZAF": "Africa", "NGA": "Africa", "KEN": "Africa", "ETH": "Africa",
    "MAR": "Africa", "DZA": "Africa", "GHA": "Africa", "TZA": "Africa", "UGA": "Africa",
    "AUS": "Oceania", "NZL": "Oceania",
}

# Ambition keywords carry more weight than generic positive sentiment
AMBITION_KEYWORDS = [
    "net-zero", "net zero", "carbon neutrality", "carbon neutral",
    "phase out", "legally committed", "binding target"
]


def score_ambition(text: str) -> float:
    """
    Returns an ambition score from 0-10 combining:
    - TextBlob sentiment polarity (baseline tone)
    - A bonus for strong ambition keywords
    """
    blob = TextBlob(text)
    sentiment_score = (blob.sentiment.polarity + 1) * 2.5  # scale -1..1 to 0..5

    keyword_hits = sum(1 for kw in AMBITION_KEYWORDS if kw.lower() in text.lower())
    keyword_score = min(keyword_hits * 1.5, 5)  # cap keyword contribution at 5

    return round(sentiment_score + keyword_score, 2)


def calculate_emissions_trend(emissions_df: pd.DataFrame, iso_code: str, start_year: int = 2013, end_year: int = 2023):
    """
    Returns the percentage change in CO2 emissions for a country
    between start_year and end_year. Positive = emissions increased.
    Returns None if data is missing for either year.
    """
    country_data = emissions_df[emissions_df["iso_code"] == iso_code]

    start_row = country_data[country_data["year"] == start_year]
    end_row = country_data[country_data["year"] == end_year]

    if start_row.empty or end_row.empty:
        return None

    start_val = start_row["co2"].values[0]
    end_val = end_row["co2"].values[0]

    if pd.isna(start_val) or pd.isna(end_val) or start_val == 0:
        return None

    return round(((end_val - start_val) / start_val) * 100, 2)


def build_policy_dataframe() -> pd.DataFrame:
    rows = []
    for iso_code, statement in POLICY_STATEMENTS.items():
        rows.append({
            "iso_code": iso_code,
            "region": REGIONS.get(iso_code, "Other"),
            "policy_statement": statement,
            "ambition_score": score_ambition(statement),
        })
    return pd.DataFrame(rows)


if __name__ == "__main__":
    df = build_policy_dataframe()
    df.to_csv("data/policy_ambition_scores.csv", index=False)
    print(df[["iso_code", "region", "ambition_score"]])
    print(f"\nTotal countries: {len(df)}")