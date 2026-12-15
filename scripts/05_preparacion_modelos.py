# ============================================================
# PROYECTO: INTERPRETABILIDAD DE MODELOS - ENAHO 2024
# ETAPA 5: PREPARACION PARA APRENDIZAJE AUTOMATICO
# Autor: Cliver Daniel Mamani Huatta
# Codigo: 231211
# ============================================================

from pathlib import Path
import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# 1. CONFIGURACION

PROYECTO = Path(__file__).resolve().parents[1]

ARCHIVO = (
    PROYECTO / "data/procesada/enaho2024_limpia.csv"
)

SALIDA = PROYECTO / "data/procesada"
TABLAS = PROYECTO / "resultados/tablas"

SALIDA.mkdir(parents=True, exist_ok=True)
TABLAS.mkdir(parents=True, exist_ok=True)

print("=" * 65)
print("ETAPA 5: PREPARACION DE DATOS PARA MODELOS")
print("=" * 65)

# 2. CARGAR DATOS

if not ARCHIVO.exists():
    raise FileNotFoundError(
        "Primero ejecuta 04_limpieza_datos.py"
    )

df = pd.read_csv(ARCHIVO)

# 3. DEFINIR VARIABLES

PREDICTORAS = [
    "P101", "P102", "P103", "P103A",
    "P104", "P104A", "P105A",
    "P110", "P111A", "P1121", "P112A"
]

NUMERICAS = ["P104", "P104A"]

CATEGORICAS = [
    v for v in PREDICTORAS
    if v not in NUMERICAS
]

X = df[PREDICTORAS].copy()

y = df["acceso_internet"].astype(int)

# Factor de expansion: se conserva separado
pesos = pd.to_numeric(
    df["FACTOR"],
    errors="coerce"
)

if pesos.isna().any() or (pesos <= 0).any():
    raise ValueError(
        "Existen factores de expansion faltantes "
        "o no positivos. Revisar FACTOR."
    )

# 4. DIVISION ENTRENAMIENTO Y PRUEBA

X_train, X_test, y_train, y_test, peso_train, peso_test = (
    train_test_split(
        X,
        y,
        pesos,
        test_size=0.20,
        random_state=42,
        stratify=y
    )
)

print("\nDIVISION DE DATOS")

print("Entrenamiento:", len(X_train))
print("Prueba:", len(X_test))

print("\nDISTRIBUCION DE CLASES - ENTRENAMIENTO")
print(y_train.value_counts().sort_index())

print("\nDISTRIBUCION DE CLASES - PRUEBA")
print(y_test.value_counts().sort_index())

# 5. PREPROCESAMIENTO NUMERICO

pipeline_numerico = Pipeline([
    ("imputacion", SimpleImputer(strategy="median")),
    ("escalado", StandardScaler())
])

# 6. PREPROCESAMIENTO CATEGORICO

pipeline_categorico = Pipeline([
    ("imputacion", SimpleImputer(
        strategy="most_frequent"
    )),
    ("codificacion", OneHotEncoder(
        handle_unknown="ignore",
        sparse_output=False
    ))
])

# 7. CONSTRUIR TRANSFORMADOR

preprocesador = ColumnTransformer([
    ("numericas", pipeline_numerico, NUMERICAS),
    ("categoricas", pipeline_categorico, CATEGORICAS)
])

# 8. AJUSTAR SOLO CON ENTRENAMIENTO

X_train_procesado = preprocesador.fit_transform(
    X_train
)

X_test_procesado = preprocesador.transform(
    X_test
)

# 9. NOMBRES DE VARIABLES TRANSFORMADAS

nombres = preprocesador.get_feature_names_out()

X_train_final = pd.DataFrame(
    X_train_procesado,
    columns=nombres
)

X_test_final = pd.DataFrame(
    X_test_procesado,
    columns=nombres
)

# 10. GUARDAR MATRICES

X_train_final.to_csv(
    SALIDA / "X_train.csv",
    index=False
)

X_test_final.to_csv(
    SALIDA / "X_test.csv",
    index=False
)

pd.DataFrame({
    "acceso_internet": y_train.values
}).to_csv(
    SALIDA / "y_train.csv",
    index=False
)

pd.DataFrame({
    "acceso_internet": y_test.values
}).to_csv(
    SALIDA / "y_test.csv",
    index=False
)

pd.DataFrame({
    "FACTOR": peso_train.values
}).to_csv(
    SALIDA / "peso_train.csv",
    index=False
)

pd.DataFrame({
    "FACTOR": peso_test.values
}).to_csv(
    SALIDA / "peso_test.csv",
    index=False
)

# 11. GUARDAR PREPROCESADOR

joblib.dump(
    preprocesador,
    SALIDA / "preprocesador.joblib"
)

# 12. RESUMEN DE PREPARACION

resumen = pd.DataFrame({
    "Indicador": [
        "Registros originales",
        "Entrenamiento",
        "Prueba",
        "Variables originales",
        "Variables transformadas",
        "Proporcion entrenamiento",
        "Proporcion prueba"
    ],
    "Resultado": [
        len(df),
        len(X_train),
        len(X_test),
        len(PREDICTORAS),
        len(nombres),
        0.80,
        0.20
    ]
})

resumen.to_csv(
    TABLAS / "resumen_preparacion.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\n" + "=" * 65)
print("PREPARACION FINALIZADA CORRECTAMENTE")
print("=" * 65)

print("Variables originales:", len(PREDICTORAS))
print("Variables transformadas:", len(nombres))

print("\nArchivos generados:")
print("- X_train.csv")
print("- X_test.csv")
print("- y_train.csv")
print("- y_test.csv")
print("- peso_train.csv")
print("- peso_test.csv")
print("- preprocesador.joblib")