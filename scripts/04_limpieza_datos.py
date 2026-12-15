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

# 2. VARIABLES PREDICTORAS

PREDICTORAS = [
    "P101", "P102", "P103", "P103A",
    "P104", "P104A", "P105A",
    "P110", "P111A", "P1121", "P112A"
]

NUMERICAS = ["P104", "P104A"]

REQUERIDAS = [
    "RESULT", "P1144", "UBIGEO", "MES"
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

print("\nBASE ORIGINAL")
print("Registros:", len(df))
print("Variables:", len(df.columns))

# 4. IDENTIFICAR FACTOR DE EXPANSION SI EXISTE

factores = [
    c for c in df.columns
    if "FACTOR" in c.upper()
]

FACTOR = factores[0] if len(factores) == 1 else None

if FACTOR:
    print("\nFactor identificado:", FACTOR)
elif len(factores) > 1:
    print("\nSe encontraron varios factores:", factores)
    print("Se conservaran fuera del modelo hasta verificarlos.")
else:
    print("\nNo se encontro factor de expansion en este archivo.")
    print("El analisis predictivo se realizara sin ponderacion.")

# 5. VERIFICAR VARIABLES

faltantes = [
    v for v in REQUERIDAS
    if v not in df.columns
]

if faltantes:
    raise ValueError(
        f"No se encontraron estas variables: {faltantes}"
    )

# 6. SELECCIONAR ENTREVISTAS COMPLETAS

df = df[df["RESULT"] == "1"].copy()

print("\nEntrevistas completas:", len(df))

# 7. VALIDAR VARIABLE OBJETIVO

df = df[df["P1144"].isin(["0", "1"])].copy()

df["acceso_internet"] = df["P1144"].astype(int)

# 8. SELECCIONAR VARIABLES

columnas = PREDICTORAS + [
    "acceso_internet",
    "UBIGEO",
    "MES"
]

if FACTOR:
    columnas.append(FACTOR)

datos = df[columnas].copy()

# 9. TRATAMIENTO DE CODIGOS ESPECIALES

datos["P104"] = datos["P104"].replace("99", pd.NA)
datos["P104A"] = datos["P104A"].replace("99", pd.NA)
datos["P105A"] = datos["P105A"].replace("9", pd.NA)

for col in PREDICTORAS:
    datos[col] = datos[col].replace(".", pd.NA)

# 10. CONVERSION NUMERICA

for col in NUMERICAS:
    datos[col] = pd.to_numeric(
        datos[col],
        errors="coerce"
    )

if FACTOR:
    datos[FACTOR] = pd.to_numeric(
        datos[FACTOR],
        errors="coerce"
    )

# 11. IDENTIFICACION GEOGRAFICA

datos["DEPARTAMENTO"] = (
    datos["UBIGEO"].str.zfill(6).str[:2]
)

# 12. AUDITORIA DE DATOS

reporte = pd.DataFrame({
    "Variable": datos.columns,
    "Faltantes": datos.isna().sum().values,
    "Porcentaje_faltantes": (
        datos.isna().mean().values * 100
    )
})

print("\nAUDITORIA DE DATOS LIMPIOS")

print(
    reporte.sort_values(
        "Porcentaje_faltantes",
        ascending=False
    ).to_string(index=False)
)

# 13. DISTRIBUCION DEL OBJETIVO

print("\nDISTRIBUCION DEL ACCESO A INTERNET")

print(
    datos["acceso_internet"]
    .value_counts()
    .sort_index()
)

# 14. GUARDAR BASE LIMPIA

datos.to_csv(
    SALIDA / "enaho2024_limpia.csv",
    index=False,
    encoding="utf-8-sig"
)

reporte.to_csv(
    TABLAS / "reporte_limpieza.csv",
    index=False,
    encoding="utf-8-sig"
)

# 15. DICCIONARIO DE VARIABLES

descripciones = {
    "P101": "Tipo de vivienda",
    "P102": "Material de paredes",
    "P103": "Material de pisos",
    "P103A": "Material de techos",
    "P104": "Numero de habitaciones",
    "P104A": "Habitaciones para dormir",
    "P105A": "Regimen de tenencia",
    "P110": "Procedencia del agua",
    "P111A": "Servicio higienico",
    "P1121": "Alumbrado electrico",
    "P112A": "Tipo de servicio electrico"
}

pd.DataFrame({
    "Variable": PREDICTORAS,
    "Descripcion": [
        descripciones[v] for v in PREDICTORAS
    ],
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

print("Base: data/procesada/enaho2024_limpia.csv")
print("Reporte: resultados/tablas/reporte_limpieza.csv")
print("Variables: resultados/tablas/variables_modelo.csv")