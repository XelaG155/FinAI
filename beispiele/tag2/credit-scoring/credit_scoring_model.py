"""
FinAI Academy - Tag 2: Credit Scoring Modell
============================================

Vollständiges Credit Scoring System mit:
- Feature Engineering
- Modelltraining (Random Forest, XGBoost)
- Kalibrierung
- Scorecard-Erstellung
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import (
    roc_auc_score, precision_recall_curve,
    average_precision_score, brier_score_loss
)
import warnings
warnings.filterwarnings('ignore')

np.random.seed(42)


class CreditScoringModel:
    """
    Production-ready Credit Scoring Model
    """

    def __init__(self):
        self.model = None
        self.scaler = StandardScaler()
        self.feature_names = None
        self.calibrated_model = None

    def generate_sample_data(self, n_samples=10000):
        """Generiert realistische Kreditdaten"""

        data = {
            'age': np.random.normal(40, 12, n_samples).clip(18, 75).astype(int),
            'annual_income': np.random.lognormal(10.8, 0.5, n_samples).astype(int),
            'employment_length': np.random.exponential(6, n_samples).clip(0, 30).astype(int),
            'home_ownership': np.random.choice(['RENT', 'OWN', 'MORTGAGE'], n_samples, p=[0.35, 0.15, 0.50]),
            'loan_amount': np.random.lognormal(9.2, 0.6, n_samples).astype(int),
            'loan_term': np.random.choice([12, 24, 36, 48, 60], n_samples),
            'interest_rate': np.random.normal(12, 4, n_samples).clip(5, 25),
            'credit_history_length': np.random.exponential(10, n_samples).clip(0, 40).astype(int),
            'num_credit_lines': np.random.poisson(5, n_samples),
            'credit_utilization': np.random.beta(2, 5, n_samples) * 100,
            'num_delinquencies': np.random.poisson(0.3, n_samples),
            'num_inquiries_6m': np.random.poisson(1.5, n_samples),
        }

        df = pd.DataFrame(data)

        # Feature Engineering
        df['debt_to_income'] = df['loan_amount'] / df['annual_income'] * 100
        df['monthly_payment'] = df['loan_amount'] / df['loan_term']
        df['payment_to_income'] = df['monthly_payment'] / (df['annual_income'] / 12) * 100

        # Generiere Ausfälle basierend auf Risikofaktoren
        default_prob = (
            0.03 +
            0.10 * (df['credit_utilization'] > 50).astype(int) +
            0.08 * (df['debt_to_income'] > 30).astype(int) +
            0.07 * (df['num_delinquencies'] > 0).astype(int) +
            0.05 * (df['employment_length'] < 2).astype(int) +
            0.04 * (df['num_inquiries_6m'] > 3).astype(int)
        )

        df['default'] = (np.random.random(n_samples) < default_prob).astype(int)

        return df

    def prepare_features(self, df):
        """Feature Engineering und Encoding"""

        df = df.copy()

        # One-Hot Encoding für kategorische Variablen
        df = pd.get_dummies(df, columns=['home_ownership'], drop_first=True)

        # Log-Transformation für schiefe Verteilungen
        df['log_income'] = np.log1p(df['annual_income'])
        df['log_loan_amount'] = np.log1p(df['loan_amount'])

        # Interaktions-Features
        df['income_per_credit_line'] = df['annual_income'] / (df['num_credit_lines'] + 1)

        # Risk Indicators
        df['high_utilization'] = (df['credit_utilization'] > 70).astype(int)
        df['recent_delinquency'] = (df['num_delinquencies'] > 0).astype(int)
        df['many_inquiries'] = (df['num_inquiries_6m'] > 3).astype(int)

        return df

    def train(self, df, target_col='default'):
        """Trainiert das Credit Scoring Modell"""

        print("=" * 60)
        print("CREDIT SCORING MODEL TRAINING")
        print("=" * 60)

        # Feature Engineering
        df_processed = self.prepare_features(df)

        # Feature-Liste (ohne Target)
        exclude_cols = [target_col, 'annual_income', 'loan_amount', 'monthly_payment']
        self.feature_names = [col for col in df_processed.columns
                              if col not in exclude_cols]

        X = df_processed[self.feature_names]
        y = df_processed[target_col]

        print(f"\nFeatures: {len(self.feature_names)}")
        print(f"Samples: {len(X):,}")
        print(f"Default Rate: {y.mean()*100:.2f}%")

        # Train-Test Split
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )

        # Skalierung
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)

        # Modelle trainieren
        models = {
            'Random Forest': RandomForestClassifier(
                n_estimators=200, max_depth=10,
                class_weight='balanced', random_state=42, n_jobs=-1
            ),
            'Gradient Boosting': GradientBoostingClassifier(
                n_estimators=200, max_depth=5,
                learning_rate=0.05, random_state=42
            )
        }

        results = {}
        print("\n" + "-" * 60)
        print("MODEL COMPARISON")
        print("-" * 60)

        for name, model in models.items():
            model.fit(X_train_scaled, y_train)
            y_prob = model.predict_proba(X_test_scaled)[:, 1]

            auc = roc_auc_score(y_test, y_prob)
            brier = brier_score_loss(y_test, y_prob)
            auprc = average_precision_score(y_test, y_prob)

            results[name] = {
                'model': model,
                'auc': auc,
                'brier': brier,
                'auprc': auprc
            }

            print(f"\n{name}:")
            print(f"  ROC-AUC:     {auc:.4f}")
            print(f"  Brier Score: {brier:.4f}")
            print(f"  AUPRC:       {auprc:.4f}")

        # Bestes Modell auswählen
        best_model_name = max(results, key=lambda x: results[x]['auc'])
        self.model = results[best_model_name]['model']

        print(f"\n→ Best Model: {best_model_name}")

        # Kalibrierung
        print("\n" + "-" * 60)
        print("MODEL CALIBRATION")
        print("-" * 60)

        self.calibrated_model = CalibratedClassifierCV(
            self.model, method='isotonic', cv=5
        )
        self.calibrated_model.fit(X_train_scaled, y_train)

        y_prob_calibrated = self.calibrated_model.predict_proba(X_test_scaled)[:, 1]
        brier_calibrated = brier_score_loss(y_test, y_prob_calibrated)

        print(f"Brier Score (vor Kalibrierung):  {results[best_model_name]['brier']:.4f}")
        print(f"Brier Score (nach Kalibrierung): {brier_calibrated:.4f}")

        # Feature Importance
        self.print_feature_importance()

        return self

    def print_feature_importance(self):
        """Zeigt Feature Importance"""

        print("\n" + "-" * 60)
        print("FEATURE IMPORTANCE")
        print("-" * 60)

        if hasattr(self.model, 'feature_importances_'):
            importance = pd.DataFrame({
                'Feature': self.feature_names,
                'Importance': self.model.feature_importances_
            }).sort_values('Importance', ascending=False)

            print(importance.head(10).to_string(index=False))

    def predict_pd(self, df):
        """Berechnet Probability of Default"""

        df_processed = self.prepare_features(df)
        X = df_processed[self.feature_names]
        X_scaled = self.scaler.transform(X)

        return self.calibrated_model.predict_proba(X_scaled)[:, 1]

    def calculate_score(self, pd_value, pdo=20, base_score=600, base_odds=50):
        """Konvertiert PD in Score-Punkte"""

        factor = pdo / np.log(2)
        offset = base_score - factor * np.log(base_odds)

        odds = (1 - pd_value) / pd_value
        score = offset + factor * np.log(odds)

        return np.round(score).astype(int)


if __name__ == "__main__":
    # Modell initialisieren
    scorer = CreditScoringModel()

    # Daten generieren
    print("Generiere Kreditdaten...")
    df = scorer.generate_sample_data(10000)

    # Modell trainieren
    scorer.train(df)

    # Beispiel-Vorhersage
    print("\n" + "=" * 60)
    print("BEISPIEL-VORHERSAGE")
    print("=" * 60)

    sample = df.head(5).copy()
    pds = scorer.predict_pd(sample)
    scores = scorer.calculate_score(pds)

    print("\nKunde | PD (%) | Score")
    print("-" * 30)
    for i, (pd, score) in enumerate(zip(pds, scores)):
        print(f"  {i+1}   | {pd*100:5.2f}  |  {score}")

    print("\n✓ Credit Scoring Modell erfolgreich erstellt!")
