# ============================================================
# PROYECTO: INTERPRETABILIDAD DE MODELOS - ENAHO 2024
# ETAPA 9: EVALUACION Y COMPARACION DE MODELOS
# Autor: Cliver Daniel Mamani Huatta
# Codigo: 231211
# Universidad Nacional del Altiplano de Puno
# ============================================================

from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib

# Backend sin interfaz grafica
matplotlib.use("Agg", force=True)

import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    matthews_corrcoef,
    confusion_matrix,
    classification_report,
    roc_curve,
    precision_recall_curve
)

# ============================================================
# 1. CONFIGURACION
# ============================================================

PROYECTO = Path(__file__).resolve().parents[1]

DATOS = PROYECTO / "data" / "procesada"

TABLAS = PROYECTO / "resultados" / "tablas"

GRAFICOS = PROYECTO / "resultados" / "graficos"

TABLAS.mkdir(parents=True, exist_ok=True)
GRAFICOS.mkdir(parents=True, exist_ok=True)

print("=" * 70)
print("ETAPA 9: EVALUACION Y COMPARACION DE MODELOS")
print("ENAHO 2024")
print("=" * 70)

# ============================================================
# 2. CARGAR DATOS Y PREDICCIONES
# ============================================================

y_test = pd.read_csv(
    DATOS / "y_test.csv"
)["acceso_internet"]

logistica = pd.read_csv(
    TABLAS / "predicciones_logistica.csv"
)

random_forest = pd.read_csv(
    TABLAS / "predicciones_random_forest.csv"
)

modelos = {
    "Regresion Logistica": logistica,
    "Random Forest": random_forest
}

# ============================================================
# 3. VALIDAR INFORMACION
# ============================================================

for nombre, resultados in modelos.items():

    if len(resultados) != len(y_test):
        raise ValueError(
            f"Cantidad de predicciones incorrecta: {nombre}"
        )

    if not np.array_equal(
        resultados["Real"].to_numpy(),
        y_test.to_numpy()
    ):
        raise ValueError(
            f"El orden de observaciones no coincide: {nombre}"
        )

print("\nDATOS CARGADOS CORRECTAMENTE")

print("Observaciones de prueba:", len(y_test))

# ============================================================
# 4. CALCULAR METRICAS
# ============================================================

metricas = []

for nombre, resultados in modelos.items():

    y_pred = resultados["Predicho"]

    prob_internet = resultados["Probabilidad_Internet"]

    y_sin_internet = (y_test == 0).astype(int)

    prob_sin_internet = 1 - prob_internet

    valores = {
        "Modelo": nombre,

        "Accuracy": accuracy_score(
            y_test, y_pred
        ),

        "Balanced_Accuracy": balanced_accuracy_score(
            y_test, y_pred
        ),

        "Precision_sin_internet": precision_score(
            y_test, y_pred,
            pos_label=0,
            zero_division=0
        ),

        "Recall_sin_internet": recall_score(
            y_test, y_pred,
            pos_label=0,
            zero_division=0
        ),

        "F1_sin_internet": f1_score(
            y_test, y_pred,
            pos_label=0,
            zero_division=0
        ),

        "Precision_con_internet": precision_score(
            y_test, y_pred,
            pos_label=1,
            zero_division=0
        ),

        "Recall_con_internet": recall_score(
            y_test, y_pred,
            pos_label=1,
            zero_division=0
        ),

        "F1_con_internet": f1_score(
            y_test, y_pred,
            pos_label=1,
            zero_division=0
        ),

        "F1_macro": f1_score(
            y_test, y_pred,
            average="macro",
            zero_division=0
        ),

        "ROC_AUC": roc_auc_score(
            y_test, prob_internet
        ),

        "AP_sin_internet": average_precision_score(
            y_sin_internet,
            prob_sin_internet
        ),

        "MCC": matthews_corrcoef(
            y_test, y_pred
        )
    }

    metricas.append(valores)

# ============================================================
# 5. TABLA COMPARATIVA
# ============================================================

comparacion = pd.DataFrame(metricas)

comparacion.to_csv(
    TABLAS / "comparacion_modelos.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\n" + "=" * 70)
print("COMPARACION DE MODELOS")
print("=" * 70)

print(
    comparacion.round(4).to_string(index=False)
)

# ============================================================
# 6. INFORMES DE CLASIFICACION
# ============================================================

for nombre, resultados in modelos.items():

    reporte = classification_report(
        y_test,
        resultados["Predicho"],
        labels=[0, 1],
        target_names=[
            "Sin Internet",
            "Con Internet"
        ],
        output_dict=True,
        zero_division=0
    )

    tabla = pd.DataFrame(reporte).transpose()

    nombre_archivo = (
        nombre.lower()
        .replace(" ", "_")
        + "_reporte.csv"
    )

    tabla.to_csv(
        TABLAS / nombre_archivo,
        encoding="utf-8-sig"
    )

    print(f"\nINFORME: {nombre}")
    print(
        classification_report(
            y_test,
            resultados["Predicho"],
            labels=[0, 1],
            target_names=[
                "Sin Internet",
                "Con Internet"
            ],
            zero_division=0
        )
    )

# ============================================================
# 7. MATRICES DE CONFUSION
# ============================================================

for nombre, resultados in modelos.items():

    matriz = confusion_matrix(
        y_test,
        resultados["Predicho"],
        labels=[0, 1]
    )

    print(f"\nMATRIZ DE CONFUSION: {nombre}")
    print(matriz)

    fig, ax = plt.subplots(figsize=(7, 6))

    imagen = ax.imshow(
        matriz,
        interpolation="nearest"
    )

    ax.set_title(
        f"Matriz de confusion - {nombre}",
        fontsize=13,
        fontweight="bold"
    )

    fig.colorbar(imagen, ax=ax)

    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])

    ax.set_xticklabels([
        "Sin Internet",
        "Con Internet"
    ])

    ax.set_yticklabels([
        "Sin Internet",
        "Con Internet"
    ])

    ax.set_xlabel("Prediccion")
    ax.set_ylabel("Valor real")

    for i in range(2):
        for j in range(2):

            ax.text(
                j, i,
                str(matriz[i, j]),
                ha="center",
                va="center",
                fontsize=14
            )

    plt.tight_layout()

    archivo = (
        nombre.lower().replace(" ", "_")
        + "_matriz_confusion.png"
    )

    plt.savefig(
        GRAFICOS / archivo,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

# ============================================================
# 8. CURVA ROC
# ============================================================

plt.figure(figsize=(8, 6))

for nombre, resultados in modelos.items():

    probabilidades = resultados[
        "Probabilidad_Internet"
    ]

    fpr, tpr, _ = roc_curve(
        y_test,
        probabilidades
    )

    auc_valor = roc_auc_score(
        y_test,
        probabilidades
    )

    plt.plot(
        fpr,
        tpr,
        label=f"{nombre} (AUC = {auc_valor:.4f})"
    )

plt.plot(
    [0, 1],
    [0, 1],
    linestyle="--",
    label="Clasificador aleatorio"
)

plt.title(
    "Curva ROC - Comparacion de modelos",
    fontweight="bold"
)

plt.xlabel("Tasa de falsos positivos")
plt.ylabel("Tasa de verdaderos positivos")

plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    GRAFICOS / "curva_roc_comparacion.png",
    dpi=300
)

plt.close()

# ============================================================
# 9. CURVA PRECISION-RECALL
# CLASE DE INTERES: SIN INTERNET
# ============================================================

plt.figure(figsize=(8, 6))

y_minoria = (y_test == 0).astype(int)

for nombre, resultados in modelos.items():

    probabilidades = (
        1 - resultados["Probabilidad_Internet"]
    )

    precision, recall, _ = precision_recall_curve(
        y_minoria,
        probabilidades
    )

    ap = average_precision_score(
        y_minoria,
        probabilidades
    )

    plt.plot(
        recall,
        precision,
        label=f"{nombre} (AP = {ap:.4f})"
    )

prevalencia = y_minoria.mean()

plt.axhline(
    prevalencia,
    linestyle="--",
    label="Prevalencia de la clase"
)

plt.title(
    "Curva Precision-Recall - Sin acceso a Internet",
    fontweight="bold"
)

plt.xlabel("Recall")
plt.ylabel("Precision")

plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    GRAFICOS / "curva_precision_recall.png",
    dpi=300
)

plt.close()

# ============================================================
# 10. GRAFICO COMPARATIVO DE METRICAS
# ============================================================

metricas_grafico = [
    "Accuracy",
    "Balanced_Accuracy",
    "F1_macro",
    "ROC_AUC"
]

posiciones = np.arange(len(metricas_grafico))

ancho = 0.35

plt.figure(figsize=(10, 6))

for i, fila in comparacion.iterrows():

    valores = [
        fila[m] for m in metricas_grafico
    ]

    desplazamiento = (
        i - (len(comparacion) - 1) / 2
    ) * ancho

    plt.bar(
        posiciones + desplazamiento,
        valores,
        ancho,
        label=fila["Modelo"]
    )

plt.xticks(
    posiciones,
    metricas_grafico,
    rotation=15
)

plt.ylim(0, 1.05)

plt.ylabel("Valor de la metrica")

plt.title(
    "Comparacion de rendimiento de modelos",
    fontweight="bold"
)

plt.legend()
plt.grid(axis="y", alpha=0.3)

plt.tight_layout()

plt.savefig(
    GRAFICOS / "comparacion_metricas.png",
    dpi=300
)

plt.close()

# ============================================================
# 11. IDENTIFICAR MEJOR MODELO
# ============================================================

mejor = comparacion.sort_values(
    "F1_macro",
    ascending=False
).iloc[0]

print("\n" + "=" * 70)
print("RESULTADO DE LA EVALUACION")
print("=" * 70)

print("Mejor modelo segun F1 Macro:", mejor["Modelo"])

print("F1 Macro:", round(mejor["F1_macro"], 4))

print(
    "Balanced Accuracy:",
    round(mejor["Balanced_Accuracy"], 4)
)

print(
    "ROC-AUC:",
    round(mejor["ROC_AUC"], 4)
)

print(
    "AP sin Internet:",
    round(mejor["AP_sin_internet"], 4)
)

print("\nARCHIVOS GENERADOS")

print("- comparacion_modelos.csv")
print("- regresion_logistica_reporte.csv")
print("- random_forest_reporte.csv")
print("- matrices de confusion")
print("- curva_roc_comparacion.png")
print("- curva_precision_recall.png")
print("- comparacion_metricas.png")

print("\n" + "=" * 70)
print("EVALUACION FINALIZADA CORRECTAMENTE")
print("=" * 70)