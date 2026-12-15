# ============================================================
# PROYECTO: INTERPRETABILIDAD DE MODELOS - ENAHO 2024
# ETAPA 6: ANALISIS EXPLORATORIO DE DATOS
# Autor: Cliver Daniel Mamani Huatta
# Codigo: 231211
# Universidad Nacional del Altiplano de Puno
# ============================================================

from pathlib import Path
import pandas as pd
import matplotlib

# ============================================================
# 1. CONFIGURACION DEL BACKEND GRAFICO
# ============================================================

# Evitar errores de Tkinter en Python 3.13
matplotlib.use("Agg", force=True)

import matplotlib.pyplot as plt

# ============================================================
# 2. CONFIGURACION DE DIRECTORIOS
# ============================================================

PROYECTO = Path(__file__).resolve().parents[1]

ARCHIVO = (
    PROYECTO /
    "data" /
    "procesada" /
    "enaho2024_limpia.csv"
)

TABLAS = PROYECTO / "resultados" / "tablas"
GRAFICOS = PROYECTO / "resultados" / "graficos"

TABLAS.mkdir(parents=True, exist_ok=True)
GRAFICOS.mkdir(parents=True, exist_ok=True)

print("=" * 65)
print("ETAPA 6: ANALISIS EXPLORATORIO DE DATOS")
print("ENAHO 2024")
print("=" * 65)

# ============================================================
# 3. COMPROBAR Y CARGAR BASE DE DATOS
# ============================================================

if not ARCHIVO.exists():
    raise FileNotFoundError(
        f"No se encontro la base de datos: {ARCHIVO}"
    )

df = pd.read_csv(
    ARCHIVO,
    encoding="utf-8-sig",
    low_memory=False
)

print("\nBASE DE DATOS CARGADA CORRECTAMENTE")

print("Registros:", len(df))
print("Variables:", len(df.columns))

# Comprobar variables necesarias

requeridas = [
    "acceso_internet",
    "DEPARTAMENTO",
    "P101", "P102", "P103", "P103A",
    "P104", "P104A", "P105A",
    "P110", "P111A", "P1121", "P112A"
]

faltantes = [
    v for v in requeridas
    if v not in df.columns
]

if faltantes:
    raise ValueError(
        f"Faltan variables necesarias: {faltantes}"
    )

# ============================================================
# 4. DISTRIBUCION DEL ACCESO A INTERNET
# ============================================================

print("\n" + "=" * 65)
print("4. DISTRIBUCION DEL ACCESO A INTERNET")
print("=" * 65)

frecuencias = (
    df["acceso_internet"]
    .value_counts()
    .reindex([0, 1], fill_value=0)
)

total = frecuencias.sum()

porcentajes = frecuencias / total * 100

resumen = pd.DataFrame({
    "Categoria": [
        "Sin Internet",
        "Con Internet"
    ],
    "Frecuencia": [
        frecuencias.loc[0],
        frecuencias.loc[1]
    ],
    "Porcentaje": [
        porcentajes.loc[0],
        porcentajes.loc[1]
    ]
})

print(resumen.to_string(index=False))

resumen.to_csv(
    TABLAS / "analisis_objetivo.csv",
    index=False,
    encoding="utf-8-sig"
)

# GRAFICO 1

plt.figure(figsize=(9, 6))

barras = plt.bar(
    resumen["Categoria"],
    resumen["Frecuencia"]
)

plt.title(
    "Distribucion del acceso a Internet - ENAHO 2024",
    fontsize=14,
    fontweight="bold"
)

plt.xlabel("Acceso a Internet", fontsize=11)
plt.ylabel("Numero de hogares", fontsize=11)

plt.grid(
    axis="y",
    linestyle="--",
    alpha=0.3
)

for barra, porcentaje in zip(
    barras,
    resumen["Porcentaje"]
):
    altura = barra.get_height()

    plt.text(
        barra.get_x() + barra.get_width() / 2,
        altura,
        f"{int(altura):,}\n({porcentaje:.2f}%)",
        ha="center",
        va="bottom",
        fontsize=10
    )

plt.tight_layout()

plt.savefig(
    GRAFICOS / "01_distribucion_internet.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

# ============================================================
# 5. ANALISIS DE VALORES FALTANTES
# ============================================================

print("\n" + "=" * 65)
print("5. ANALISIS DE VALORES FALTANTES")
print("=" * 65)

predictoras = [
    "P101", "P102", "P103", "P103A",
    "P104", "P104A", "P105A",
    "P110", "P111A", "P1121", "P112A"
]

faltantes_df = pd.DataFrame({
    "Variable": predictoras,
    "Faltantes": [
        df[v].isna().sum()
        for v in predictoras
    ]
})

faltantes_df["Porcentaje"] = (
    faltantes_df["Faltantes"] / len(df) * 100
)

faltantes_df = faltantes_df.sort_values(
    "Porcentaje",
    ascending=True
)

print(faltantes_df.to_string(index=False))

faltantes_df.to_csv(
    TABLAS / "faltantes_predictoras.csv",
    index=False,
    encoding="utf-8-sig"
)

# GRAFICO 2

plt.figure(figsize=(10, 7))

barras = plt.barh(
    faltantes_df["Variable"],
    faltantes_df["Porcentaje"]
)

plt.title(
    "Valores faltantes por variable predictora",
    fontsize=14,
    fontweight="bold"
)

plt.xlabel("Valores faltantes (%)", fontsize=11)
plt.ylabel("Variables predictoras", fontsize=11)

plt.grid(
    axis="x",
    linestyle="--",
    alpha=0.3
)

for barra in barras:

    ancho = barra.get_width()

    plt.text(
        ancho + 0.05,
        barra.get_y() + barra.get_height() / 2,
        f"{ancho:.2f}%",
        va="center",
        fontsize=9
    )

plt.tight_layout()

plt.savefig(
    GRAFICOS / "02_datos_faltantes.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

# ============================================================
# 6. ACCESO A INTERNET POR DEPARTAMENTO
# ============================================================

print("\n" + "=" * 65)
print("6. ACCESO A INTERNET POR DEPARTAMENTO")
print("=" * 65)

departamentos = (
    df.groupby("DEPARTAMENTO")["acceso_internet"]
    .agg(
        Total_hogares="count",
        Hogares_con_internet="sum",
        Porcentaje_con_internet="mean"
    )
    .reset_index()
)

departamentos["Porcentaje_con_internet"] *= 100

departamentos = departamentos.sort_values(
    "Porcentaje_con_internet",
    ascending=True
)

print(departamentos.to_string(index=False))

departamentos.to_csv(
    TABLAS / "acceso_departamentos.csv",
    index=False,
    encoding="utf-8-sig"
)

# GRAFICO 3

plt.figure(figsize=(11, 9))

barras = plt.barh(
    departamentos["DEPARTAMENTO"],
    departamentos["Porcentaje_con_internet"]
)

plt.title(
    "Acceso a Internet por departamento - ENAHO 2024",
    fontsize=14,
    fontweight="bold"
)

plt.xlabel(
    "Hogares con acceso a Internet (%)",
    fontsize=11
)

plt.ylabel(
    "Codigo de departamento",
    fontsize=11
)

plt.xlim(0, 110)

plt.grid(
    axis="x",
    linestyle="--",
    alpha=0.3
)

for barra in barras:

    ancho = barra.get_width()

    plt.text(
        ancho + 0.5,
        barra.get_y() + barra.get_height() / 2,
        f"{ancho:.1f}%",
        va="center",
        fontsize=8
    )

plt.tight_layout()

plt.savefig(
    GRAFICOS / "03_internet_departamentos.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

# ============================================================
# 7. RESUMEN ESTADISTICO DE VARIABLES NUMERICAS
# ============================================================

print("\n" + "=" * 65)
print("7. RESUMEN ESTADISTICO")
print("=" * 65)

numericas = ["P104", "P104A"]

estadisticas = df[numericas].describe().T

print(estadisticas.to_string())

estadisticas.to_csv(
    TABLAS / "estadisticas_descriptivas.csv",
    encoding="utf-8-sig"
)

# ============================================================
# 8. FINALIZACION
# ============================================================

print("\n" + "=" * 65)
print("ANALISIS EXPLORATORIO FINALIZADO CORRECTAMENTE")
print("=" * 65)

print("\nTABLAS GENERADAS:")

print("- analisis_objetivo.csv")
print("- faltantes_predictoras.csv")
print("- acceso_departamentos.csv")
print("- estadisticas_descriptivas.csv")

print("\nGRAFICOS GENERADOS:")

print("- 01_distribucion_internet.png")
print("- 02_datos_faltantes.png")
print("- 03_internet_departamentos.png")

print("\nUbicacion de resultados:")
print(GRAFICOS)

print("\nTODOS LOS RESULTADOS FUERON GUARDADOS CORRECTAMENTE")