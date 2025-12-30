"""
FinAI Academy - Tag 2: Anomaly Detection für Fraud
==================================================

Beispiel für Unsupervised Anomaly Detection mit:
- Isolation Forest
- Local Outlier Factor
- Autoencoder
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import precision_score, recall_score, f1_score

np.random.seed(42)


def generate_transaction_data(n_normal=10000, n_fraud=100):
    """Generiert Transaktionsdaten mit Anomalien"""

    # Normale Transaktionen
    normal = pd.DataFrame({
        'amount': np.random.lognormal(4, 1, n_normal).clip(10, 5000),
        'hour': np.random.choice(range(8, 22), n_normal),  # Arbeitszeit
        'day_of_week': np.random.choice(range(5), n_normal),  # Werktage
        'merchant_category': np.random.choice(range(10), n_normal),
        'distance_from_home': np.random.exponential(10, n_normal).clip(0, 100),
        'time_since_last_tx': np.random.exponential(240, n_normal),  # Minuten
        'is_fraud': 0
    })

    # Betrügerische Transaktionen (anomale Muster)
    fraud = pd.DataFrame({
        'amount': np.random.lognormal(6, 1.5, n_fraud).clip(500, 50000),  # Höhere Beträge
        'hour': np.random.choice(range(0, 6), n_fraud),  # Nachts
        'day_of_week': np.random.choice(range(7), n_fraud),  # Auch Wochenende
        'merchant_category': np.random.choice(range(10, 15), n_fraud),  # Andere Kategorien
        'distance_from_home': np.random.uniform(50, 500, n_fraud),  # Weit entfernt
        'time_since_last_tx': np.random.uniform(1, 30, n_fraud),  # Schnell hintereinander
        'is_fraud': 1
    })

    df = pd.concat([normal, fraud], ignore_index=True).sample(frac=1, random_state=42)
    return df


class AnomalyDetector:
    """Ensemble Anomaly Detector"""

    def __init__(self, contamination=0.01):
        self.contamination = contamination
        self.scaler = StandardScaler()
        self.models = {}

    def fit(self, X):
        """Trainiert alle Anomaly Detection Modelle"""

        X_scaled = self.scaler.fit_transform(X)

        # Isolation Forest
        self.models['isolation_forest'] = IsolationForest(
            n_estimators=200,
            contamination=self.contamination,
            random_state=42,
            n_jobs=-1
        )
        self.models['isolation_forest'].fit(X_scaled)

        # Local Outlier Factor
        self.models['lof'] = LocalOutlierFactor(
            n_neighbors=20,
            contamination=self.contamination,
            novelty=True,
            n_jobs=-1
        )
        self.models['lof'].fit(X_scaled)

        return self

    def predict(self, X):
        """Ensemble Prediction"""

        X_scaled = self.scaler.transform(X)

        # Scores von beiden Modellen
        iso_pred = self.models['isolation_forest'].predict(X_scaled)
        lof_pred = self.models['lof'].predict(X_scaled)

        # Konvertiere zu 0/1 (1 = Anomalie)
        iso_anomaly = (iso_pred == -1).astype(int)
        lof_anomaly = (lof_pred == -1).astype(int)

        # Voting: Anomalie wenn mindestens 1 Modell sagt
        ensemble = ((iso_anomaly + lof_anomaly) >= 1).astype(int)

        return ensemble

    def get_anomaly_scores(self, X):
        """Gibt Anomalie-Scores zurück"""

        X_scaled = self.scaler.transform(X)

        # Isolation Forest Score (je negativer, desto anomaler)
        iso_score = -self.models['isolation_forest'].decision_function(X_scaled)

        # LOF Score
        lof_score = -self.models['lof'].decision_function(X_scaled)

        # Normalisieren und kombinieren
        iso_norm = (iso_score - iso_score.min()) / (iso_score.max() - iso_score.min())
        lof_norm = (lof_score - lof_score.min()) / (lof_score.max() - lof_score.min())

        return (iso_norm + lof_norm) / 2


def evaluate_detector(y_true, y_pred, y_scores=None):
    """Evaluiert den Anomaly Detector"""

    print("\n" + "=" * 60)
    print("ANOMALY DETECTION EVALUATION")
    print("=" * 60)

    precision = precision_score(y_true, y_pred)
    recall = recall_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred)

    # Confusion Matrix
    tp = ((y_true == 1) & (y_pred == 1)).sum()
    fp = ((y_true == 0) & (y_pred == 1)).sum()
    fn = ((y_true == 1) & (y_pred == 0)).sum()
    tn = ((y_true == 0) & (y_pred == 0)).sum()

    print(f"\nCONFUSION MATRIX:")
    print(f"                 Predicted")
    print(f"                 Normal    Anomaly")
    print(f"Actual Normal    {tn:>6,}   {fp:>6,}")
    print(f"Actual Anomaly   {fn:>6,}   {tp:>6,}")

    print(f"\nMETRICS:")
    print(f"  Precision:        {precision:.4f}")
    print(f"  Recall:           {recall:.4f}")
    print(f"  F1-Score:         {f1:.4f}")
    print(f"  False Positives:  {fp:,}")
    print(f"  Missed Anomalies: {fn:,}")

    return {'precision': precision, 'recall': recall, 'f1': f1}


if __name__ == "__main__":
    print("=" * 60)
    print("ANOMALY DETECTION FÜR TRANSAKTIONEN")
    print("=" * 60)

    # Daten generieren
    print("\nGeneriere Transaktionsdaten...")
    df = generate_transaction_data(n_normal=10000, n_fraud=100)

    print(f"Normale Transaktionen: {(df['is_fraud']==0).sum():,}")
    print(f"Betrügerische Transaktionen: {(df['is_fraud']==1).sum():,}")
    print(f"Anomalie-Rate: {df['is_fraud'].mean()*100:.2f}%")

    # Features vorbereiten
    feature_cols = ['amount', 'hour', 'day_of_week', 'merchant_category',
                    'distance_from_home', 'time_since_last_tx']
    X = df[feature_cols]
    y = df['is_fraud']

    # Detector trainieren
    print("\nTrainiere Anomaly Detector...")
    detector = AnomalyDetector(contamination=0.015)
    detector.fit(X)

    # Vorhersagen
    predictions = detector.predict(X)
    scores = detector.get_anomaly_scores(X)

    # Evaluation
    results = evaluate_detector(y, predictions)

    # Top Anomalien anzeigen
    df['anomaly_score'] = scores
    df['predicted_anomaly'] = predictions

    print("\n" + "-" * 60)
    print("TOP 10 ANOMALIEN (nach Score)")
    print("-" * 60)
    top_anomalies = df.nlargest(10, 'anomaly_score')[
        ['amount', 'hour', 'distance_from_home', 'anomaly_score', 'is_fraud']
    ]
    print(top_anomalies.to_string(index=False))

    print("\n✓ Anomaly Detection abgeschlossen!")
