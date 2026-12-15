# ============================================================
# PROYECTO: INTERPRETABILIDAD DE MODELOS - ENAHO 2024
# Autor: Cliver Daniel Mamani Huatta
# Codigo: 231211
# Universidad Nacional del Altiplano de Puno
# ============================================================

from pathlib import Path
import pandas as pd
import sys

# ============================================================
# 1. CONFIGURACION DEL PROYECTO
# ============================================================

PROYECTO = Path(__file__).resolve().parents[1]

ARCHIVO = PROYECTO / "data" / "original" / "Enaho01-2024-100.csv"

SALIDA = PROYECTO / "resultados" / "tablas"

SALIDA.mkdir(parents=True, exist_ok=True)


# ============================================================
# 2. VERIFICAR ARCHIVO
# ============================================================

print("=" * 65)
print("EXPLORACION INICIAL DE LA ENAHO 2024")
print("=" * 65)

if not ARCHIVO.exists():
    raise FileNotFoundError(
        f"No se encontro la base de datos: {ARCHIVO}"
    )

print("\nArchivo localizado correctamente.")
print(f"Tamano: {ARCHIVO.stat().st_size / 1024:.2f} KB")


# ============================================================
# 3. CARGAR BASE DE DATOS
# ============================================================

df = pd.read_csv(
    ARCHIVO,
    encoding="cp1252",
    sep=",",
    dtype="string",
    keep_default_na=False,
    na_filter=False,
    low_memory=False
)

# Normalizar nombres de columnas
df.columns = df.columns.str.strip()

# Eliminar espacios innecesarios
for columna in df.columns:
    df[columna] = df[columna].str.strip()

# Convertir solamente celdas vacias en valores faltantes.
# Los puntos (.) se conservan para su revision posterior.

df = df.replace("", pd.NA)


# ============================================================
# 4. DIMENSIONES DE LA BASE
# ============================================================

print("\n" + "=" * 65)
print("DIMENSIONES DE LA BASE DE DATOS")
print("=" * 65)

print(f"Registros: {df.shape[0]:,}")
print(f"Variables: {df.shape[1]:,}")


# ============================================================
# 5. VARIABLES DISPONIBLES
# ============================================================

print("\n" + "=" * 65)
print("VARIABLES DISPONIBLES")
print("=" * 65)

for numero, variable in enumerate(df.columns, start=1):
    print(f"{numero:03d}. {variable}")

variables = pd.DataFrame({
    "Numero": range(1, len(df.columns) + 1),
    "Variable": df.columns
})

variables.to_csv(
    SALIDA / "variables_disponibles.csv",
    index=False,
    encoding="utf-8-sig"
)


# ============================================================
# 6. PRIMEROS REGISTROS
# ============================================================

print("\n" + "=" * 65)
print("PRIMEROS CINCO REGISTROS")
print("=" * 65)

columnas_muestra = [
    "AÑO",
    "MES",
    "UBIGEO",
    "RESULT",
    "P1144",
    "FACTOR"
]

columnas_muestra = [
    c for c in columnas_muestra if c in df.columns
]

print(
    df[columnas_muestra]
    .head()
    .to_string(index=False)
)


# ============================================================
# 7. INFORMACION GENERAL
# ============================================================

print("\n" + "=" * 65)
print("INFORMACION GENERAL")
print("=" * 65)

print("Cantidad de filas:", len(df))
print("Cantidad de columnas:", len(df.columns))

print("\nTipos de datos:")

print(df.dtypes.value_counts())


# ============================================================
# 8. AUDITORIA DE CELDAS VACIAS
# ============================================================

print("\n" + "=" * 65)
print("AUDITORIA DE CELDAS VACIAS")
print("=" * 65)

vacios = df.isna().sum()

porcentaje_vacios = (
    df.isna().mean() * 100
)

# ============================================================
# 9. IDENTIFICAR MARCADORES DE PUNTO
# ============================================================

puntos = df.apply(
    lambda columna: columna.eq(".").sum()
)

porcentaje_puntos = (
    puntos / len(df) * 100
)

resumen = pd.DataFrame({
    "Variable": df.columns,
    "Celdas_vacias": vacios.values,
    "Porcentaje_vacios": porcentaje_vacios.values,
    "Marcador_punto": puntos.values,
    "Porcentaje_punto": porcentaje_puntos.values
})

resumen = resumen.sort_values(
    "Porcentaje_vacios",
    ascending=False
)

print("\nVARIABLES CON MAS CELDAS VACIAS:")

print(
    resumen[resumen["Celdas_vacias"] > 0]
    .head(20)
    .to_string(index=False)
)

print("\nTOTAL DE CELDAS VACIAS:", int(vacios.sum()))

print("TOTAL DE MARCADORES PUNTO:", int(puntos.sum()))


# ============================================================
# 10. RESULTADO DE ENCUESTA Y ACCESO A INTERNET
# ============================================================

print("\n" + "=" * 65)
print("DISTRIBUCION DE VARIABLES PRINCIPALES")
print("=" * 65)

for variable in ["RESULT", "P1144"]:

    if variable in df.columns:

        print(f"\nDistribucion de {variable}:")

        print(
            df[variable]
            .value_counts(dropna=False)
            .sort_index()
        )


# ============================================================
# 11. GUARDAR RESULTADOS
# ============================================================

resumen.to_csv(
    SALIDA / "resumen_datos_faltantes.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\n" + "=" * 65)
print("EXPLORACION FINALIZADA CORRECTAMENTE")
print("=" * 65)

print("\nArchivos generados:")
print("- variables_disponibles.csv")
print("- resumen_datos_faltantes.csv")