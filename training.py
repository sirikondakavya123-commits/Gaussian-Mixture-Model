import pandas as pd
import joblib

from sklearn.preprocessing import StandardScaler
from sklearn.mixture import GaussianMixture

df = pd.read_csv(
    "data/cleaned_customers.csv"
)

# Numerical Features
X = df.select_dtypes(include="number")

scaler = StandardScaler()

X_scaled = scaler.fit_transform(X)

gmm = GaussianMixture(
    n_components=4,
    random_state=42
)

gmm.fit(X_scaled)

clusters = gmm.predict(X_scaled)

df["Cluster"] = clusters

df.to_csv(
    "data/clustered_customers.csv",
    index=False
)

joblib.dump(
    gmm,
    "models/gmm_model.pkl"
)

joblib.dump(
    scaler,
    "models/scaler.pkl"
)

print("Model Saved")