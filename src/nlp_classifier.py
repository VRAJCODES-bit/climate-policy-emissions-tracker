"""
Trains a lightweight ML classifier (TF-IDF + Logistic Regression) to
categorize climate policy statements into Low/Medium/High ambition tiers.

Note: training labels are bootstrapped from the existing rule-based
ambition scores (weak supervision), since no external labeled dataset
exists for this task. This is a demo-scale model, not production-grade.
"""

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from policy_data import build_policy_dataframe


def label_tier(score: float) -> str:
    if score < 4:
        return "Low"
    elif score < 6:
        return "Medium"
    else:
        return "High"


def train_classifier():
    df = build_policy_dataframe()
    df["tier"] = df["ambition_score"].apply(label_tier)

    vectorizer = TfidfVectorizer(stop_words="english", max_features=200)
    X = vectorizer.fit_transform(df["policy_statement"])
    y = df["tier"]

    model = LogisticRegression(max_iter=1000)
    model.fit(X, y)

    return model, vectorizer, df


def predict_tier(text: str, model, vectorizer) -> str:
    X = vectorizer.transform([text])
    return model.predict(X)[0]


if __name__ == "__main__":
    model, vectorizer, df = train_classifier()
    df["predicted_tier"] = model.predict(vectorizer.transform(df["policy_statement"]))
    accuracy = (df["tier"] == df["predicted_tier"]).mean()
    print(df[["iso_code", "tier", "predicted_tier"]])
    print(f"\nTraining accuracy: {accuracy:.2%} (bootstrapped labels — see docstring)")