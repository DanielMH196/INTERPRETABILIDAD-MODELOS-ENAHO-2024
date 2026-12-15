# ============================================================
# PROYECTO: INTERPRETABILIDAD DE MODELOS - ENAHO 2024
# ETAPA 5: PREPARACION DE DATOS
# Autor: Cliver Daniel Mamani Huatta
# Codigo: 231211
# Universidad Nacional del Altiplano de Puno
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

# ============================================================
# 1. CONFIGURACION
# ============================================================

PROYECTO = Path(__file__).resolve().parents[1]

ARCHIVO = PROYECTO / "data/procesada/enaho2024_limpia.csv"

SALIDA = PROYECTO / "data/procesada"
TABLAS = PROYECTO / "resultados/tablas"

SALIDA.mkdir(parents=True, exist_ok=True)
TABLAS.mkdir(parents=True, exist_ok=True)

print("=" * 70)
print("ETAPA 5: PREPARACION DE DATOS")
print("ENAHO 2024 - SEGUNDO TRIMESTRE")
print("=" * 70)

# ============================================================
# 2. CARGAR BASE DE DATOS
# ============================================================

if not ARCHIVO.exists():
    raise FileNotFoundError(
        "No se encuentra la base limpia. Ejecuta primero el programa 04."
    )

df = pd.read_csv(ARCHIVO, low_memory=False)

print("\nBASE CARGADA CORRECTAMENTE")
print("Registros:", len(df))
print("Variables:", len(df.columns))

# ============================================================
# 3. DEFINICION DE VARIABLES
# ============================================================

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

OBJETIVO = "acceso_internet"

faltantes = [
    v for v in PREDICTORAS + [OBJETIVO]
    if v not in df.columns
]

if faltantes:
    raise ValueError(f"Variables no encontradas: {faltantes}")

X = df[PREDICTORAS].copy()

y = pd.to_numeric(
    df[OBJETIVO],
    errors="coerce"
)

if y.isna().any():
    raise ValueError("La variable objetivo contiene datos faltantes.")

y = y.astype(int)

if not set(y.unique()).issubset({0, 1}):
    raise ValueError("La variable objetivo debe contener 0 y 1.")

# ============================================================
# 4. TRATAMIENTO DE P112A
# ============================================================

print("\nTRATAMIENTO DE P112A")

electricidad = pd.to_numeric(
    X["P1121"],
    errors="coerce"
)

# Convertir primero a texto para admitir categorias
X["P112A"] = X["P112A"].astype("string")

medidor_faltante = X["P112A"].isna()

no_aplica = electricidad.eq(0)

# Verificar que los faltantes sean estructurales
if not medidor_faltante.equals(no_aplica):
    raise ValueError(
        "El patron de P112A no coincide con P1121. "
        "Revisar los registros."
    )

cantidad_no_aplica = int(no_aplica.sum())

# Categoria especial para hogares donde no corresponde
X.loc[no_aplica, "P112A"] = "NO_APLICA"

print("Registros no aplicables:", cantidad_no_aplica)
print("Categoria asignada: NO_APLICA")

# ============================================================
# 5. TRATAMIENTO DE VARIABLES CATEGORICAS
# ============================================================

print("\nTRATAMIENTO DE VARIABLES CATEGORICAS")

for variable in CATEGORICAS:

    X[variable] = (
        X[variable]
        .astype("string")
        .fillna("SIN_DATO")
        .astype(str)
    )

    print(
        variable,
        "- Categorias:",
        X[variable].nunique()
    )

# ============================================================
# 6. TRATAMIENTO DE VARIABLES NUMERICAS
# ============================================================

print("\nTRATAMIENTO DE VARIABLES NUMERICAS")

for variable in NUMERICAS:

    X[variable] = pd.to_numeric(
        X[variable],
        errors="coerce"
    )

print(X[NUMERICAS].isna().sum())

# ============================================================
# 7. DIVISION DE DATOS
# ============================================================

indices = np.arange(len(df))

idx_train, idx_test = train_test_split(
    indices,
    test_size=0.20,
    random_state=42,
    stratify=y
)

X_train = X.iloc[idx_train].copy()
X_test = X.iloc[idx_test].copy()

y_train = y.iloc[idx_train].copy()
y_test = y.iloc[idx_test].copy()

print("\nDISTRIBUCION DEL OBJETIVO")
print(y.value_counts().sort_index())

print("\nDIVISION DE DATOS")
print("Entrenamiento:", len(X_train))
print("Prueba:", len(X_test))

# ============================================================
# 8. PREPROCESAMIENTO NUMERICO
# ============================================================

pipeline_numerico = Pipeline([
    (
        "imputacion",
        SimpleImputer(
            strategy="median",
            add_indicator=True
        )
    ),
    (
        "escalado",
        StandardScaler()
    )
])

# ============================================================
# 9. PREPROCESAMIENTO CATEGORICO
# ============================================================

pipeline_categorico = Pipeline([
    (
        "codificacion",
        OneHotEncoder(
            handle_unknown="ignore",
            sparse_output=False
        )
    )
])

# ============================================================
# 10. TRANSFORMADOR
# ============================================================

preprocesador = ColumnTransformer([
    (
        "numericas",
        pipeline_numerico,
        NUMERICAS
    ),
    (
        "categoricas",
        pipeline_categorico,
        CATEGORICAS
    )
])

# ============================================================
# 11. AJUSTAR PREPROCESADOR
# ============================================================

print("\nAJUSTANDO PREPROCESADOR...")

X_train_procesado = preprocesador.fit_transform(
    X_train
)

X_test_procesado = preprocesador.transform(
    X_test
)

nombres = preprocesador.get_feature_names_out()

X_train_final = pd.DataFrame(
    X_train_procesado,
    columns=nombres
)

X_test_final = pd.DataFrame(
    X_test_procesado,
    columns=nombres
)

# ============================================================
# 12. GUARDAR MATRICES
# ============================================================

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

# ============================================================
# 13. CONSERVAR FACTOR AUXILIAR
# ============================================================

if "FACTOR" in df.columns:

    pesos = pd.to_numeric(
        df["FACTOR"],
        errors="coerce"
    )

    if pesos.isna().any() or (pesos <= 0).any():
        raise ValueError("El factor contiene valores invalidos.")

    pd.DataFrame({
        "FACTOR": pesos.iloc[idx_train].values
    }).to_csv(
        SALIDA / "peso_train.csv",
        index=False
    )

    pd.DataFrame({
        "FACTOR": pesos.iloc[idx_test].values
    }).to_csv(
        SALIDA / "peso_test.csv",
        index=False
    )

    print("\nFACTOR CONSERVADO")
    print("No se utilizo como predictor ni ponderador.")

# ============================================================
# 14. GUARDAR PREPROCESADOR
# ============================================================

joblib.dump(
    preprocesador,
    SALIDA / "preprocesador.joblib"
)

# ============================================================
# 15. GUARDAR VARIABLES TRANSFORMADAS
# ============================================================

pd.DataFrame({
    "Variable_transformada": nombres
}).to_csv(
    TABLAS / "variables_transformadas.csv",
    index=False,
    encoding="utf-8-sig"
)

# ============================================================
# 16. AUDITORIA DE VARIABLES
# ============================================================

auditoria = pd.DataFrame({
    "Variable": PREDICTORAS,
    "Tipo": [
        "Numerica" if v in NUMERICAS else "Categorica"
        for v in PREDICTORAS
    ],
    "Faltantes_originales": [
        df[v].isna().sum()
        for v in PREDICTORAS
    ]
})

auditoria.to_csv(
    TABLAS / "auditoria_preparacion.csv",
    index=False,
    encoding="utf-8-sig"
)

# ============================================================
# 17. RESUMEN DE PREPARACION
# ============================================================

resumen = pd.DataFrame({
    "Indicador": [
        "Registros originales",
        "Entrenamiento",
        "Prueba",
        "Variables originales",
        "Variables transformadas",
        "Registros P112A no aplicables",
        "Porcentaje entrenamiento",
        "Porcentaje prueba"
    ],
    "Resultado": [
        len(df),
        len(X_train),
        len(X_test),
        len(PREDICTORAS),
        len(nombres),
        cantidad_no_aplica,
        80,
        20
    ]
})

resumen.to_csv(
    TABLAS / "resumen_preparacion.csv",
    index=False,
    encoding="utf-8-sig"
)

# ============================================================
# 18. RESULTADO FINAL
# ============================================================

print("\n" + "=" * 70)
print("PREPARACION FINALIZADA CORRECTAMENTE")
print("=" * 70)

print("Registros conservados:", len(df))
print("Entrenamiento:", X_train_final.shape)
print("Prueba:", X_test_final.shape)
print("Variables originales:", len(PREDICTORAS))
print("Variables transformadas:", len(nombres))
print("P112A no aplicables:", cantidad_no_aplica)

print("\nARCHIVOS GENERADOS:")
print("- X_train.csv")
print("- X_test.csv")
print("- y_train.csv")
print("- y_test.csv")
print("- preprocesador.joblib")
print("- variables_transformadas.csv")
print("- auditoria_preparacion.csv")
print("- resumen_preparacion.csv")

print("\nETAPA 5 COMPLETADA CORRECTAMENTE")