# ============================================================
# PROYECTO: INTERPRETABILIDAD DE MODELOS - ENAHO 2024
# ETAPA 10: INTERPRETABILIDAD MEDIANTE SHAP
# Autor: Cliver Daniel Mamani Huatta
# Codigo: 231211
# Universidad Nacional del Altiplano de Puno
# ============================================================

from pathlib import Path
import pandas as pd
import numpy as np
import joblib
import shap
import matplotlib

# Evitar errores de Tkinter
matplotlib.use("Agg", force=True)

import matplotlib.pyplot as plt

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
print("ETAPA 10: INTERPRETABILIDAD MEDIANTE SHAP")
print("ENAHO 2024")
print("=" * 70)

# ============================================================
# 2. CARGAR MODELO Y DATOS
# ============================================================

modelo = joblib.load(
    DATOS / "modelo_random_forest.joblib"
)

X_train = pd.read_csv(
    DATOS / "X_train.csv"
)

X_test = pd.read_csv(
    DATOS / "X_test.csv"
)

y_test = pd.read_csv(
    DATOS / "y_test.csv"
)["acceso_internet"]

predicciones = pd.read_csv(
    TABLAS / "predicciones_random_forest.csv"
)

print("\nMODELO CARGADO CORRECTAMENTE")

print("Datos de entrenamiento:", X_train.shape)
print("Datos de prueba:", X_test.shape)

# ============================================================
# 3. SELECCIONAR MUESTRA DE EXPLICACION
# ============================================================

# Utilizar una muestra reproducible de 300 observaciones

cantidad = min(300, len(X_test))

indices = np.random.RandomState(42).choice(
    len(X_test),
    size=cantidad,
    replace=False
)

# Identificar un falso negativo:
# Hogar sin Internet clasificado como hogar con Internet

falsos_negativos = np.where(
    (y_test.to_numpy() == 0) &
    (predicciones["Predicho"].to_numpy() == 1)
)[0]

if len(falsos_negativos) > 0:

    caso_seleccionado = int(falsos_negativos[0])

    print("\nCaso individual seleccionado:")
    print("Hogar sin Internet clasificado incorrectamente.")

else:

    caso_seleccionado = int(indices[0])

    print("\nSe selecciono una observacion de la muestra.")

if caso_seleccionado not in indices:
    indices = np.append(indices, caso_seleccionado)

X_muestra = X_test.iloc[indices].copy()

posicion_caso = np.where(
    indices == caso_seleccionado
)[0][0]

# ============================================================
# 4. CONSTRUIR EXPLICADOR SHAP
# ============================================================

print("\nConstruyendo TreeExplainer...")

# Fondo de referencia

background = X_train.sample(
    n=min(100, len(X_train)),
    random_state=42
)

explainer = shap.TreeExplainer(
    modelo,
    data=background,
    feature_perturbation="interventional",
    model_output="probability"
)

print("Explainer construido correctamente.")

# ============================================================
# 5. CALCULAR VALORES SHAP
# ============================================================

print("\nCalculando valores SHAP...")

valores_shap = explainer.shap_values(
    X_muestra
)

# ============================================================
# 6. IDENTIFICAR CLASE 0 Y CLASE 1
# ============================================================

if isinstance(valores_shap, list):

    shap_sin_internet = np.asarray(
        valores_shap[0]
    )

    shap_con_internet = np.asarray(
        valores_shap[1]
    )

else:

    valores_shap = np.asarray(valores_shap)

    if valores_shap.ndim == 3:

        if valores_shap.shape[-1] == 2:

            shap_sin_internet = valores_shap[:, :, 0]

            shap_con_internet = valores_shap[:, :, 1]

        elif valores_shap.shape[0] == 2:

            shap_sin_internet = valores_shap[0]

            shap_con_internet = valores_shap[1]

        else:

            raise ValueError(
                "No se pudo identificar el eje de clases SHAP."
            )

    elif valores_shap.ndim == 2:

        raise ValueError(
            "SHAP devolvio una sola salida. "
            "Verificar la version de SHAP y las salidas del modelo."
        )

    else:

        raise ValueError(
            "Formato de valores SHAP no reconocido."
        )

# Valor base de la clase 0

valor_base = np.asarray(
    explainer.expected_value
)

if valor_base.ndim == 0:
    base_sin_internet = float(valor_base)
else:
    base_sin_internet = float(
        valor_base.reshape(-1)[0]
    )

print("\nVALORES SHAP CALCULADOS")

print("Observaciones explicadas:", len(X_muestra))
print("Variables:", X_muestra.shape[1])

# ============================================================
# 7. IMPORTANCIA GLOBAL SHAP
# ============================================================

importancias = np.abs(
    shap_sin_internet
).mean(axis=0)

tabla_importancia = pd.DataFrame({
    "Variable": X_muestra.columns,
    "Importancia_SHAP": importancias
})

tabla_importancia = tabla_importancia.sort_values(
    "Importancia_SHAP",
    ascending=False
)

tabla_importancia.to_csv(
    TABLAS / "importancia_shap.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\n15 VARIABLES MAS IMPORTANTES SEGUN SHAP")

print(
    tabla_importancia.head(15).to_string(index=False)
)

# ============================================================
# 8. GRAFICO SHAP SUMMARY
# ============================================================

print("\nGenerando grafico SHAP Summary...")

shap.summary_plot(
    shap_sin_internet,
    X_muestra,
    max_display=15,
    show=False
)

plt.gcf().set_size_inches(11, 8)

plt.title(
    "SHAP Summary - Prediccion de hogares sin Internet",
    fontsize=13,
    fontweight="bold"
)

plt.tight_layout()

plt.savefig(
    GRAFICOS / "04_shap_summary.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

# ============================================================
# 9. GRAFICO SHAP BAR
# ============================================================

print("Generando grafico SHAP Bar...")

shap.summary_plot(
    shap_sin_internet,
    X_muestra,
    plot_type="bar",
    max_display=15,
    show=False
)

plt.gcf().set_size_inches(10, 7)

plt.title(
    "Importancia global de variables - SHAP",
    fontsize=13,
    fontweight="bold"
)

plt.tight_layout()

plt.savefig(
    GRAFICOS / "05_shap_bar.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

# ============================================================
# 10. EXPLICACION INDIVIDUAL
# ============================================================

print("\nGenerando explicacion individual...")

explicacion = shap.Explanation(
    values=shap_sin_internet[posicion_caso],
    base_values=base_sin_internet,
    data=X_muestra.iloc[posicion_caso].to_numpy(),
    feature_names=list(X_muestra.columns)
)

shap.plots.waterfall(
    explicacion,
    max_display=15,
    show=False
)

plt.gcf().set_size_inches(11, 8)

plt.title(
    "Explicacion individual SHAP - Sin Internet",
    fontsize=13,
    fontweight="bold"
)

plt.tight_layout()

plt.savefig(
    GRAFICOS / "06_shap_waterfall.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

# ============================================================
# 11. GUARDAR VALORES SHAP
# ============================================================

tabla_shap = pd.DataFrame(
    shap_sin_internet,
    columns=X_muestra.columns
)

tabla_shap.to_csv(
    TABLAS / "valores_shap.csv",
    index=False,
    encoding="utf-8-sig"
)

# ============================================================
# 12. INFORMACION DEL CASO INDIVIDUAL
# ============================================================

probabilidades = modelo.predict_proba(
    X_muestra.iloc[[posicion_caso]]
)[0]

informacion_caso = pd.DataFrame({
    "Indicador": [
        "Clase real",
        "Clase predicha",
        "Probabilidad sin Internet",
        "Probabilidad con Internet",
        "Valor base SHAP clase 0"
    ],
    "Resultado": [
        int(y_test.iloc[caso_seleccionado]),
        int(predicciones["Predicho"].iloc[caso_seleccionado]),
        probabilidades[0],
        probabilidades[1],
        base_sin_internet
    ]
})

informacion_caso.to_csv(
    TABLAS / "caso_individual_shap.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\nINFORMACION DEL CASO INDIVIDUAL")

print(informacion_caso.to_string(index=False))

# ============================================================
# 13. FINALIZACION
# ============================================================

print("\n" + "=" * 70)
print("INTERPRETABILIDAD SHAP FINALIZADA")
print("=" * 70)

print("\nTABLAS GENERADAS:")
print("- importancia_shap.csv")
print("- valores_shap.csv")
print("- caso_individual_shap.csv")

print("\nGRAFICOS GENERADOS:")
print("- 04_shap_summary.png")
print("- 05_shap_bar.png")
print("- 06_shap_waterfall.png")

print("\nUBICACION:")
print(GRAFICOS)

print("\nPROCESO FINALIZADO CORRECTAMENTE")