# ============================================================
# ETAPA 8: RANDOM FOREST
# PROYECTO: INTERPRETABILIDAD DE MODELOS - ENAHO 2024
# ============================================================

from pathlib import Path
import pandas as pd
import joblib

from sklearn.ensemble import RandomForestClassifier

PROYECTO = Path(__file__).resolve().parents[1]

DATOS = PROYECTO / "data/procesada"
SALIDA = PROYECTO / "resultados/tablas"

SALIDA.mkdir(parents=True, exist_ok=True)

print("=" * 65)
print("ETAPA 8: RANDOM FOREST")
print("=" * 65)

# CARGAR DATOS

X_train = pd.read_csv(DATOS / "X_train.csv")
X_test = pd.read_csv(DATOS / "X_test.csv")

y_train = pd.read_csv(DATOS / "y_train.csv").iloc[:, 0]
y_test = pd.read_csv(DATOS / "y_test.csv").iloc[:, 0]

print("\nDatos cargados correctamente.")
print("Entrenamiento:", X_train.shape)
print("Prueba:", X_test.shape)

# CONSTRUIR MODELO

modelo = RandomForestClassifier(
    n_estimators=400,
    max_features="sqrt",
    min_samples_leaf=3,
    class_weight="balanced_subsample",
    random_state=42,
    n_jobs=-1
)

# ENTRENAR

print("\nEntrenando Random Forest...")

modelo.fit(X_train, y_train)

# PREDICCIONES

predicciones = modelo.predict(X_test)

probabilidades = modelo.predict_proba(X_test)[:, 1]

# GUARDAR MODELO

joblib.dump(
    modelo,
    DATOS / "modelo_random_forest.joblib"
)

# GUARDAR PREDICCIONES

resultados = pd.DataFrame({
    "Real": y_test,
    "Predicho": predicciones,
    "Probabilidad_Internet": probabilidades
})

resultados.to_csv(
    SALIDA / "predicciones_random_forest.csv",
    index=False,
    encoding="utf-8-sig"
)

# IMPORTANCIA DE VARIABLES

importancias = pd.DataFrame({
    "Variable": X_train.columns,
    "Importancia": modelo.feature_importances_
})

importancias = importancias.sort_values(
    "Importancia",
    ascending=False
)

importancias.to_csv(
    SALIDA / "importancia_random_forest.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\nMODELO ENTRENADO CORRECTAMENTE")

print("\n15 VARIABLES MAS IMPORTANTES")

print(importancias.head(15).to_string(index=False))

print("\nArchivos generados:")
print("- modelo_random_forest.joblib")
print("- predicciones_random_forest.csv")
print("- importancia_random_forest.csv")

print("\nRANDOM FOREST FINALIZADO")