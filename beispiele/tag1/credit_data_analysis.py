"""
FinAI Academy - Tag 1: Erste Schritte mit Finanzdaten
=====================================================

Dieses Beispiel zeigt grundlegende Datenanalyse für Kreditdaten.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, roc_auc_score

# Setze Random Seed für Reproduzierbarkeit
np.random.seed(42)


def generate_credit_data(n_samples=5000):
    """
    Generiert synthetische Kreditdaten für Übungszwecke.

    Returns:
        DataFrame mit Kundendaten und Ausfall-Label
    """
    # Kundenmerkmale
    age = np.random.normal(45, 15, n_samples).clip(18, 80).astype(int)
    income = np.random.lognormal(10.5, 0.5, n_samples).astype(int)
    employment_years = np.random.exponential(8, n_samples).clip(0, 40).astype(int)
    credit_score = np.random.normal(650, 100, n_samples).clip(300, 850).astype(int)
    existing_loans = np.random.poisson(1.5, n_samples)
    loan_amount = np.random.lognormal(9.5, 0.7, n_samples).astype(int)

    # Berechne Schulden-Einkommens-Verhältnis
    debt_to_income = (loan_amount / 12) / (income / 12) * 100

    # Generiere realistische Ausfallwahrscheinlichkeiten
    default_prob = (
        0.02 +
        0.15 * (credit_score < 600).astype(int) +
        0.10 * (debt_to_income > 40).astype(int) +
        0.08 * (employment_years < 2).astype(int) +
        0.05 * (existing_loans > 3).astype(int)
    )

    default = (np.random.random(n_samples) < default_prob).astype(int)

    return pd.DataFrame({
        'alter': age,
        'einkommen': income,
        'beschaeftigung_jahre': employment_years,
        'credit_score': credit_score,
        'bestehende_kredite': existing_loans,
        'kreditbetrag': loan_amount,
        'schulden_einkommen_ratio': debt_to_income.round(2),
        'ausfall': default
    })


def explorative_analyse(df):
    """
    Führt eine explorative Datenanalyse durch.
    """
    print("=" * 60)
    print("EXPLORATIVE DATENANALYSE")
    print("=" * 60)

    print("\n1. DATASET-ÜBERBLICK")
    print("-" * 40)
    print(f"Anzahl Datensätze: {len(df):,}")
    print(f"Anzahl Features: {len(df.columns) - 1}")
    print(f"Ausfallrate: {df['ausfall'].mean()*100:.2f}%")

    print("\n2. STATISTISCHE KENNZAHLEN")
    print("-" * 40)
    print(df.describe().round(2).to_string())

    print("\n3. KORRELATION MIT AUSFALL")
    print("-" * 40)
    correlations = df.corr()['ausfall'].drop('ausfall').sort_values()
    print(correlations.round(4).to_string())

    print("\n4. AUSFALLRATE NACH CREDIT SCORE")
    print("-" * 40)
    bins = [300, 500, 600, 700, 850]
    labels = ['Sehr niedrig (300-500)', 'Niedrig (500-600)',
              'Mittel (600-700)', 'Gut (700-850)']
    df['score_gruppe'] = pd.cut(df['credit_score'], bins=bins, labels=labels)
    print(df.groupby('score_gruppe')['ausfall'].agg(['mean', 'count']).round(4))


def train_baseline_model(df):
    """
    Trainiert ein einfaches Baseline-Modell.
    """
    print("\n" + "=" * 60)
    print("MODELL-TRAINING")
    print("=" * 60)

    # Features und Target
    feature_cols = ['alter', 'einkommen', 'beschaeftigung_jahre',
                    'credit_score', 'bestehende_kredite', 'kreditbetrag',
                    'schulden_einkommen_ratio']

    X = df[feature_cols]
    y = df['ausfall']

    # Train-Test-Split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    print(f"\nTraining Set: {len(X_train):,} Samples")
    print(f"Test Set: {len(X_test):,} Samples")

    # Skalierung
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Modell trainieren
    model = LogisticRegression(random_state=42, max_iter=1000)
    model.fit(X_train_scaled, y_train)

    # Vorhersagen
    y_pred = model.predict(X_test_scaled)
    y_prob = model.predict_proba(X_test_scaled)[:, 1]

    # Evaluation
    print("\n" + "-" * 40)
    print("KLASSIFIKATIONSREPORT")
    print("-" * 40)
    print(classification_report(y_test, y_pred, target_names=['Kein Ausfall', 'Ausfall']))

    print(f"\nROC-AUC Score: {roc_auc_score(y_test, y_prob):.4f}")

    # Feature Importance
    print("\n" + "-" * 40)
    print("FEATURE IMPORTANCE (Koeffizienten)")
    print("-" * 40)
    importance = pd.DataFrame({
        'Feature': feature_cols,
        'Koeffizient': model.coef_[0]
    }).sort_values('Koeffizient', key=abs, ascending=False)
    print(importance.to_string(index=False))

    return model, scaler


if __name__ == "__main__":
    # Daten generieren
    print("Generiere Kreditdaten...")
    df = generate_credit_data(5000)

    # Explorative Analyse
    explorative_analyse(df)

    # Modell trainieren
    model, scaler = train_baseline_model(df)

    print("\n" + "=" * 60)
    print("FERTIG! Modell erfolgreich trainiert.")
    print("=" * 60)
