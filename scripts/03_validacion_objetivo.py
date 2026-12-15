# ============================================================
# PROYECTO: INTERPRETABILIDAD DE MODELOS - ENAHO 2024
# VALIDACION DE LA VARIABLE OBJETIVO
# Autor: Cliver Daniel Mamani Huatta
# Codigo: 231211
# Universidad Nacional del Altiplano de Puno
# ============================================================

from pathlib import Path
import pandas as pd

# ============================================================
# 1. CONFIGURACION
# ============================================================

PROYECTO = Path(__file__).resolve().parents[1]

ARCHIVO = (
    PROYECTO / "data" / "original" /
    "Enaho01-2024-100.csv"
)

SALIDA_TABLAS = PROYECTO / "resultados" / "tablas"
SALIDA_DATOS = PROYECTO / "data" / "procesada"

SALIDA_TABLAS.mkdir(parents=True, exist_ok=True)
SALIDA_DATOS.mkdir(parents=True, exist_ok=True)

print("=" * 65)
print("VALIDACION DE LA VARIABLE OBJETIVO - ENAHO 2024")
print("=" * 65)

# ============================================================
# 2. CARGAR BASE DE DATOS
# ============================================================

if not ARCHIVO.exists():
    raise FileNotFoundError(f"No existe el archivo: {ARCHIVO}")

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

for columna in df.columns:
    df[columna] = df[columna].str.strip()

df = df.replace("", pd.NA)

print("\nBase de datos cargada correctamente.")
print("Registros originales:", len(df))

# ============================================================
# 3. VERIFICAR VARIABLES
# ============================================================

requeridas = ["RESULT", "P1144", "UBIGEO", "MES"]

for variable in requeridas:
    if variable not in df.columns:
        raise ValueError(
            f"No se encuentra la variable {variable}"
        )

# ============================================================
# 4. SELECCIONAR ENTREVISTAS COMPLETAS
# ============================================================

completas = df[df["RESULT"] == "1"].copy()

print("\nENTREVISTAS COMPLETAS")
print("Total:", len(completas))

# ============================================================
# 5. VALIDAR RESPUESTAS DE INTERNET
# ============================================================

print("\nDISTRIBUCION ORIGINAL DE P1144")

print(
    completas["P1144"]
    .value_counts(dropna=False)
    .sort_index()
)

validos = completas[
    completas["P1144"].isin(["0", "1"])
].copy()

no_validos = completas[
    ~completas["P1144"].isin(["0", "1"])
].copy()

print("\nREGISTROS VALIDOS:")
print(len(validos))

print("REGISTROS NO VALIDOS:")
print(len(no_validos))

# ============================================================
# 6. CREAR VARIABLE OBJETIVO BINARIA
# ============================================================

validos["acceso_internet"] = (
    validos["P1144"].map({
        "0": 0,
        "1": 1
    }).astype("int8")
)

# ============================================================
# 7. DISTRIBUCION DE LA VARIABLE OBJETIVO
# ============================================================

frecuencias = (
    validos["acceso_internet"]
    .value_counts()
    .sort_index()
)

porcentajes = (
    validos["acceso_internet"]
    .value_counts(normalize=True)
    .sort_index() * 100
)

distribucion = pd.DataFrame({
    "Codigo": [0, 1],
    "Categoria": [
        "Sin acceso a Internet",
        "Con acceso a Internet"
    ],
    "Frecuencia": [
        frecuencias.get(0, 0),
        frecuencias.get(1, 0)
    ],
    "Porcentaje": [
        porcentajes.get(0, 0),
        porcentajes.get(1, 0)
    ]
})

print("\nDISTRIBUCION DE LA VARIABLE OBJETIVO")
print(distribucion.to_string(index=False))

# ============================================================
# 8. IDENTIFICAR DEPARTAMENTOS
# ============================================================

validos["DEPARTAMENTO"] = (
    validos["UBIGEO"]
    .str.zfill(6)
    .str[:2]
)

# ============================================================
# 9. DISTRIBUCION POR DEPARTAMENTO
# ============================================================

departamentos = (
    validos.groupby("DEPARTAMENTO")
    .agg(
        Hogares=("acceso_internet", "size"),
        Con_internet=("acceso_internet", "sum"),
        Sin_internet=(
            "acceso_internet",
            lambda x: (x == 0).sum()
        )
    )
    .reset_index()
)

departamentos["Porcentaje_con_internet"] = (
    departamentos["Con_internet"] /
    departamentos["Hogares"] * 100
)

print("\nDISTRIBUCION POR DEPARTAMENTO")
print(departamentos.to_string(index=False))

# ============================================================
# 10. ANALISIS COMPLEMENTARIO DE PUNO
# ============================================================

puno = validos[
    validos["DEPARTAMENTO"] == "21"
].copy()

print("\nRESULTADOS PARA PUNO")

print("Total de entrevistas validas:", len(puno))

print(
    puno["acceso_internet"]
    .value_counts()
    .sort_index()
)

# ============================================================
# 11. DISTRIBUCION MENSUAL
# ============================================================

mensual = (
    validos.groupby("MES")
    .agg(
        Hogares=("acceso_internet", "size"),
        Con_internet=("acceso_internet", "sum")
    )
    .reset_index()
)

mensual["Porcentaje_con_internet"] = (
    mensual["Con_internet"] /
    mensual["Hogares"] * 100
)

# ============================================================
# 12. GUARDAR RESULTADOS
# ============================================================

distribucion.to_csv(
    SALIDA_TABLAS / "distribucion_objetivo.csv",
    index=False,
    encoding="utf-8-sig"
)

departamentos.to_csv(
    SALIDA_TABLAS / "distribucion_departamentos.csv",
    index=False,
    encoding="utf-8-sig"
)

mensual.to_csv(
    SALIDA_TABLAS / "distribucion_mensual.csv",
    index=False,
    encoding="utf-8-sig"
)

puno.to_csv(
    SALIDA_TABLAS / "analisis_complementario_puno.csv",
    index=False,
    encoding="utf-8-sig"
)

validos.to_csv(
    SALIDA_DATOS / "enaho2024_objetivo_validado.csv",
    index=False,
    encoding="utf-8-sig"
)

# ============================================================
# 13. RESUMEN FINAL
# ============================================================

print("\n" + "=" * 65)
print("VALIDACION FINALIZADA CORRECTAMENTE")
print("=" * 65)

print("Registros originales:", len(df))
print("Entrevistas completas:", len(completas))
print("Registros validos:", len(validos))
print("Registros excluidos:", len(no_validos))

print("\nVariable objetivo: acceso_internet")
print("Clase 0: Sin acceso a Internet")
print("Clase 1: Con acceso a Internet")

print("\nArchivos generados:")
print("- distribucion_objetivo.csv")
print("- distribucion_departamentos.csv")
print("- distribucion_mensual.csv")
print("- analisis_complementario_puno.csv")
print("- enaho2024_objetivo_validado.csv")