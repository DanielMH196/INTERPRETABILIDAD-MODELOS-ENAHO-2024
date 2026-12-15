# ============================================================
# ETAPA 7: REGRESION LOGISTICA
# PROYECTO: INTERPRETABILIDAD DE MODELOS - ENAHO 2024
# ============================================================

from pathlib import Path
import pandas as pd
import joblib

from sklearn.linear_model import LogisticRegression

PROYECTO = Path(__file__).resolve().parents[1]

DATOS = PROYECTO / "data/procesada"
SALIDA = PROYECTO / "resultados/tablas"

SALIDA.mkdir(parents=True, exist_ok=True)

print("=" * 65)
print("ETAPA 7: REGRESION LOGISTICA")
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

modelo = LogisticRegression(
    class_weight="balanced",
    max_iter=3000,
    random_state=42
)

# ENTRENAR

print("\nEntrenando modelo...")

modelo.fit(X_train, y_train)

# PREDICCIONES

predicciones = modelo.predict(X_test)

probabilidades = modelo.predict_proba(X_test)[:, 1]

# GUARDAR MODELO

joblib.dump(
    modelo,
    DATOS / "modelo_logistico.joblib"
)

# GUARDAR PREDICCIONES

resultados = pd.DataFrame({
    "Real": y_test,
    "Predicho": predicciones,
    "Probabilidad_Internet": probabilidades
})

resultados.to_csv(
    SALIDA / "predicciones_logistica.csv",
    index=False,
    encoding="utf-8-sig"
)

# COEFICIENTES

coeficientes = pd.DataFrame({
    "Variable": X_train.columns,
    "Coeficiente": modelo.coef_[0]
})

coeficientes["Valor_absoluto"] = (
    coeficientes["Coeficiente"].abs()
)

coeficientes = coeficientes.sort_values(
    "Valor_absoluto",
    ascending=False
)

coeficientes.to_csv(
    SALIDA / "coeficientes_logistica.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\nMODELO ENTRENADO CORRECTAMENTE")

print("\nIntercepto:", modelo.intercept_[0])

print("\nVARIABLES CON MAYOR COEFICIENTE ABSOLUTO")

print(coeficientes.head(15).to_string(index=False))

print("\nArchivos generados:")
print("- modelo_logistico.joblib")
print("- predicciones_logistica.csv")
print("- coeficientes_logistica.csv")

print("\nREGRESION LOGISTICA FINALIZADA")