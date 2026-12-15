# ============================================================
# PROYECTO: INTERPRETABILIDAD DE MODELOS - ENAHO 2024
# ETAPA 4: LIMPIEZA Y SELECCION DE VARIABLES
# Autor: Cliver Daniel Mamani Huatta
# Codigo: 231211
# Universidad Nacional del Altiplano de Puno
# ============================================================

from pathlib import Path
import pandas as pd

# 1. CONFIGURACION

PROYECTO = Path(__file__).resolve().parents[1]

ARCHIVO = PROYECTO / "data/original/Enaho01-2024-100.csv"

SALIDA = PROYECTO / "data/procesada"
TABLAS = PROYECTO / "resultados/tablas"

SALIDA.mkdir(parents=True, exist_ok=True)
TABLAS.mkdir(parents=True, exist_ok=True)

# 2. VARIABLES DEL PROYECTO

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

REQUERIDAS = [
    "RESULT", "P1144", "UBIGEO",
    "MES", "FACTOR"
] + PREDICTORAS

print("=" * 65)
print("ETAPA 4: LIMPIEZA DE DATOS ENAHO 2024")
print("=" * 65)

# 3. CARGAR BASE ORIGINAL

if not ARCHIVO.exists():
    raise FileNotFoundError(f"No existe: {ARCHIVO}")

df = pd.read_csv(
    ARCHIVO,
    encoding="cp1252",
    sep=",",
    dtype="string",
    keep_default_na=False,
    na_filter=False,
    low_memory=False
)

df.columns = df.columns.str.strip()

for col in df.columns:
    df[col] = df[col].str.strip()

df = df.replace("", pd.NA)

print("\nBase original:", df.shape)

# 4. COMPROBAR VARIABLES

faltantes = [
    v for v in REQUERIDAS
    if v not in df.columns
]

if faltantes:
    raise ValueError(
        f"Faltan variables: {faltantes}"
    )

# 5. SELECCIONAR ENTREVISTAS COMPLETAS

df = df[df["RESULT"] == "1"].copy()

print("Entrevistas completas:", len(df))

# 6. VALIDAR VARIABLE OBJETIVO

df = df[df["P1144"].isin(["0", "1"])].copy()

df["acceso_internet"] = (
    df["P1144"].astype(int)
)

# 7. SELECCIONAR VARIABLES

columnas = (
    PREDICTORAS +
    ["acceso_internet", "FACTOR",
     "UBIGEO", "MES"]
)

datos = df[columnas].copy()

# 8. TRATAMIENTO DE CODIGOS DE MISSING

# Codigos especiales documentados por INEI
datos["P104"] = datos["P104"].replace("99", pd.NA)
datos["P104A"] = datos["P104A"].replace("99", pd.NA)
datos["P105A"] = datos["P105A"].replace("9", pd.NA)

# Los puntos se consideran valores sin respuesta
# en las variables predictoras seleccionadas.

for col in PREDICTORAS:
    datos[col] = datos[col].replace(".", pd.NA)

# 9. CONVERSION DE VARIABLES NUMERICAS

for col in NUMERICAS:
    datos[col] = pd.to_numeric(
        datos[col],
        errors="coerce"
    )

# 10. CONVERSION DEL FACTOR DE EXPANSION

datos["FACTOR"] = pd.to_numeric(
    datos["FACTOR"],
    errors="coerce"
)

# 11. IDENTIFICACION GEOGRAFICA

datos["DEPARTAMENTO"] = (
    datos["UBIGEO"]
    .str.zfill(6)
    .str[:2]
)

# 12. AUDITORIA DE DATOS LIMPIOS

reporte = pd.DataFrame({
    "Variable": datos.columns,
    "Faltantes": datos.isna().sum().values,
    "Porcentaje_faltantes": (
        datos.isna().mean().values * 100
    )
})

print("\nDATOS FALTANTES DESPUES DE LA LIMPIEZA")

print(
    reporte.sort_values(
        "Porcentaje_faltantes",
        ascending=False
    ).to_string(index=False)
)

# 13. DISTRIBUCION DE LA VARIABLE OBJETIVO

print("\nDISTRIBUCION DEL ACCESO A INTERNET")

print(
    datos["acceso_internet"]
    .value_counts()
    .sort_index()
)

# 14. INFORMACION GENERAL

print("\nDIMENSIONES DE LA BASE LIMPIA")
print("Registros:", len(datos))
print("Variables:", len(datos.columns))

print("\nVARIABLES PREDICTORAS:")
print(PREDICTORAS)

# 15. GUARDAR BASE LIMPIA

archivo_salida = (
    SALIDA / "enaho2024_limpia.csv"
)

datos.to_csv(
    archivo_salida,
    index=False,
    encoding="utf-8-sig"
)

reporte.to_csv(
    TABLAS / "reporte_limpieza.csv",
    index=False,
    encoding="utf-8-sig"
)

pd.DataFrame({
    "Variable": PREDICTORAS,
    "Tipo": [
        "Numerica" if v in NUMERICAS
        else "Categorica"
        for v in PREDICTORAS
    ]
}).to_csv(
    TABLAS / "variables_modelo.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\n" + "=" * 65)
print("LIMPIEZA FINALIZADA CORRECTAMENTE")
print("=" * 65)

print("Base generada: data/procesada/enaho2024_limpia.csv")
print("Reporte: resultados/tablas/reporte_limpieza.csv")