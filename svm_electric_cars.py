import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pandas_profiling import ProfileReport
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import SVR
from sklearn.metrics import mean_squared_error, r2_score

# 1. Charger le dataset
df = pd.read_csv("Electric_cars_dataset.csv")

# 2. Informations générales
print("=== Informations générales ===")
print(df.info())
print("\n=== Statistiques descriptives ===")
print(df.describe())
print("\n=== Valeurs manquantes ===")
print(df.isnull().sum())

# 3. Rapport pandas-profiling
profile = ProfileReport(df, title="Profilage Electric Cars", explorative=True)
profile.to_file("electric_cars_profile.html")
print("Rapport de profilage généré : electric_cars_profile.html")

# 4. Supprimer les doublons
df = df.drop_duplicates()

# 5. Gestion des valeurs manquantes simples (exemple : suppression)
df = df.dropna()

# 6. Encodage des variables catégorielles
categorical_cols = df.select_dtypes(include=['object']).columns
for col in categorical_cols:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])

# 7. Sélection des caractéristiques et de la cible
# On suppose que la colonne 'Price' est la cible
X = df.drop('Expected Price ($1k)', axis=1)
y = df['Expected Price ($1k)'].astype(float)

# 8. Normalisation
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# 9. Séparation train/test
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42
)

# 10. Modèle SVM
svm_model = SVR(kernel='rbf')
svm_model.fit(X_train, y_train)

# 11. Prédiction
y_pred = svm_model.predict(X_test)

# 12. Évaluation
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)
print(f"Mean Squared Error: {mse}")
print(f"R2 Score: {r2}")

# 13. Graphique réel vs prédit
plt.figure(figsize=(10,6))
plt.scatter(y_test, y_pred, alpha=0.5)
plt.xlabel("Prix Réel")
plt.ylabel("Prix Prévu")
plt.title("SVM - Réel vs Prévu")
plt.savefig("svm_real_vs_pred.png")
plt.close()
print("Graphique généré : svm_real_vs_pred.png")
