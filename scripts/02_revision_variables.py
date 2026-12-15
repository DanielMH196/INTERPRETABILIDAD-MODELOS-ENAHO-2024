# ============================================================
# PROYECTO: INTERPRETABILIDAD DE MODELOS - ENAHO 2024
# AUDITORIA Y VALIDACION DE VARIABLES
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

ARCHIVO = PROYECTO / "data" / "original" / "Enaho01-2024-100.csv"

SALIDA = PROYECTO / "resultados" / "tablas"

SALIDA.mkdir(parents=True, exist_ok=True)


# ============================================================
# 2. CARGAR DATOS
# ============================================================

if not ARCHIVO.exists():
    raise FileNotFoundError(
        f"No se encontro el archivo: {ARCHIVO}"
    )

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

# Convertir solamente celdas vacias.
# No convertir automaticamente los puntos en valores faltantes.

df = df.replace("", pd.NA)


# ============================================================
# 3. VERIFICAR VARIABLES NECESARIAS
# ============================================================

requeridas = [
    "RESULT",
    "P1144",
    "UBIGEO",
    "MES",
    "FACTOR"
]

faltantes_columnas = [
    variable for variable in requeridas
    if variable not in df.columns
]

if faltantes_columnas:
    raise ValueError(
        f"Faltan variables necesarias: {faltantes_columnas}"
    )


# ============================================================
# 4. PRESENTACION
# ============================================================

print("=" * 65)
print("AUDITORIA DE DATOS - ENAHO 2024")
print("=" * 65)

print("\nDIMENSIONES:")
print("Registros:", len(df))
print("Variables:", len(df.columns))


# ============================================================
# 5. RESULTADO DE LA ENCUESTA
# ============================================================

print("\n" + "=" * 65)
print("DISTRIBUCION DEL RESULTADO DE LA ENCUESTA")
print("=" * 65)

print(
    df["RESULT"]
    .value_counts(dropna=False)
    .sort_index()
)


# ============================================================
# 6. RESULTADO VS ACCESO A INTERNET
# ============================================================

print("\n" + "=" * 65)
print("RESULTADO DE ENCUESTA VS ACCESO A INTERNET")
print("=" * 65)

resultado = df["RESULT"].fillna("VACIO")

internet = df["P1144"].fillna("VACIO")

cruce = pd.crosstab(
    resultado,
    internet,
    margins=True
)

print(cruce)


# ============================================================
# 7. ENTREVISTAS COMPLETAS
# ============================================================

print("\n" + "=" * 65)
print("ENTREVISTAS COMPLETAS")
print("=" * 65)

completas = df[
    df["RESULT"] == "1"
].copy()

print("Total de entrevistas completas:", len(completas))


# ============================================================
# 8. ACCESO A INTERNET EN ENTREVISTAS COMPLETAS
# ============================================================

print("\n" + "=" * 65)
print("ACCESO A INTERNET EN ENTREVISTAS COMPLETAS")
print("=" * 65)

distribucion = completas[
    "P1144"
].value_counts(dropna=False).sort_index()

print(distribucion)

validos = completas[
    completas["P1144"].isin(["0", "1"])
].copy()

print("\nRegistros con respuesta valida en P1144:", len(validos))

print(
    "Registros excluidos por respuesta no valida:",
    len(completas) - len(validos)
)


# ============================================================
# 9. IDENTIFICACION DEL DEPARTAMENTO
# ============================================================

df["DEPARTAMENTO"] = (
    df["UBIGEO"]
    .str.zfill(6)
    .str[:2]
)

completas["DEPARTAMENTO"] = (
    completas["UBIGEO"]
    .str.zfill(6)
    .str[:2]
)


# ============================================================
# 10. ANALISIS DE PUNO
# ============================================================

print("\n" + "=" * 65)
print("RESULTADOS CORRESPONDIENTES A PUNO")
print("=" * 65)

puno = completas[
    completas["DEPARTAMENTO"] == "21"
].copy()

print("Entrevistas completas en Puno:", len(puno))

print("\nDistribucion de acceso a Internet en Puno:")

print(
    puno["P1144"]
    .value_counts(dropna=False)
    .sort_index()
)


# ============================================================
# 11. DISTRIBUCION MENSUAL
# ============================================================

print("\n" + "=" * 65)
print("DISTRIBUCION POR MES")
print("=" * 65)

print(
    df["MES"]
    .value_counts(dropna=False)
    .sort_index()
)


# ============================================================
# 12. AUDITORIA DE VALORES VACIOS
# ============================================================

print("\n" + "=" * 65)
print("AUDITORIA DE VALORES VACIOS")
print("=" * 65)

vacios = df.isna().sum()

puntos = df.apply(
    lambda columna: columna.eq(".").sum()
)

faltantes = pd.DataFrame({
    "Variable": df.columns,
    "Celdas_vacias": vacios.values,
    "Porcentaje_vacios": (
        vacios.values / len(df) * 100
    ),
    "Marcador_punto": puntos.values,
    "Porcentaje_punto": (
        puntos.values / len(df) * 100
    )
})

faltantes = faltantes.sort_values(
    "Porcentaje_vacios",
    ascending=False
)

print("\nVARIABLES CON MAS CELDAS VACIAS:")

print(
    faltantes.head(20).to_string(index=False)
)

print("\nTotal de celdas vacias:", int(vacios.sum()))

print("Total de marcadores punto:", int(puntos.sum()))


# ============================================================
# 13. GUARDAR TABLAS
# ============================================================

cruce.to_csv(
    SALIDA / "tabla_resultado_internet.csv",
    encoding="utf-8-sig"
)

faltantes.to_csv(
    SALIDA / "datos_faltantes.csv",
    index=False,
    encoding="utf-8-sig"
)

# Tabla resumida de la variable objetivo

resumen_objetivo = pd.DataFrame({
    "Categoria": distribucion.index.astype(str),
    "Frecuencia": distribucion.values
})

resumen_objetivo.to_csv(
    SALIDA / "revision_faltantes.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\n" + "=" * 65)
print("AUDITORIA FINALIZADA CORRECTAMENTE")
print("=" * 65)

print("\nTablas generadas:")
print("- tabla_resultado_internet.csv")
print("- datos_faltantes.csv")
print("- revision_faltantes.csv")