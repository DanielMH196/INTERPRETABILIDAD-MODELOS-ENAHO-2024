# ============================================================
# PROYECTO: INTERPRETABILIDAD DE MODELOS - ENAHO 2024
# ETAPA 11: INTERPRETABILIDAD MEDIANTE LIME
# Autor: Cliver Daniel Mamani Huatta
# Codigo: 231211
# Universidad Nacional del Altiplano de Puno
# ============================================================

from pathlib import Path
import pandas as pd
import numpy as np
import joblib
import matplotlib

# Evitar errores de Tkinter
matplotlib.use("Agg", force=True)

import matplotlib.pyplot as plt

from lime.lime_tabular import LimeTabularExplainer

# ============================================================
# 1. CONFIGURACION
# ============================================================

PROYECTO = Path(__file__).resolve().parents[1]

DATOS = PROYECTO / "data" / "procesada"

TABLAS = PROYECTO / "resultados" / "tablas"

GRAFICOS = PROYECTO / "resultados" / "graficos"

EXPLICACIONES = PROYECTO / "resultados" / "explicaciones"

TABLAS.mkdir(parents=True, exist_ok=True)
GRAFICOS.mkdir(parents=True, exist_ok=True)
EXPLICACIONES.mkdir(parents=True, exist_ok=True)

print("=" * 70)
print("ETAPA 11: INTERPRETABILIDAD MEDIANTE LIME")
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

print("Entrenamiento:", X_train.shape)
print("Prueba:", X_test.shape)

# ============================================================
# 3. COMPROBAR CONSISTENCIA
# ============================================================

if list(X_train.columns) != list(X_test.columns):
    raise ValueError(
        "Las columnas de entrenamiento y prueba no coinciden."
    )

if len(predicciones) != len(y_test):
    raise ValueError(
        "Las predicciones no coinciden con los datos de prueba."
    )

if not np.array_equal(
    predicciones["Real"].to_numpy(),
    y_test.to_numpy()
):
    raise ValueError(
        "El orden de las observaciones no coincide."
    )

# ============================================================
# 4. IDENTIFICAR CASO INDIVIDUAL
# ============================================================

falsos_negativos = np.where(
    (y_test.to_numpy() == 0) &
    (predicciones["Predicho"].to_numpy() == 1)
)[0]

if len(falsos_negativos) > 0:

    caso = int(falsos_negativos[0])

    print("\nCASO SELECCIONADO:")
    print("Hogar sin Internet clasificado como hogar con Internet.")

else:

    caso = 0

    print("\nNo existen falsos negativos.")
    print("Se utilizara la primera observacion de prueba.")

X_caso = X_test.iloc[caso].to_numpy(dtype=float)

# ============================================================
# 5. IDENTIFICAR VARIABLES CATEGORICAS
# ============================================================

nombres_variables = list(X_train.columns)

indices_categoricos = [
    i
    for i, nombre in enumerate(nombres_variables)
    if nombre.startswith("categoricas__")
]

nombres_categoricos = {
    i: ["No (0)", "Si (1)"]
    for i in indices_categoricos
}

print("\nVARIABLES CATEGORICAS:", len(indices_categoricos))

print(
    "VARIABLES NUMERICAS:",
    len(nombres_variables) - len(indices_categoricos)
)

# ============================================================
# 6. CREAR EXPLICADOR LIME
# ============================================================

print("\nConstruyendo explicador LIME...")

explicador = LimeTabularExplainer(
    training_data=X_train.to_numpy(dtype=float),

    feature_names=nombres_variables,

    class_names=[
        "Sin Internet",
        "Con Internet"
    ],

    categorical_features=indices_categoricos,

    categorical_names=nombres_categoricos,

    mode="classification",

    discretize_continuous=True,

    discretizer="quartile",

    random_state=42
)

print("Explicador LIME construido correctamente.")

# ============================================================
# 7. FUNCION DE PREDICCION
# ============================================================

def predecir_probabilidades(datos):

    datos = pd.DataFrame(
        datos,
        columns=nombres_variables
    )

    return modelo.predict_proba(datos)

# ============================================================
# 8. EXPLICAR PREDICCION INDIVIDUAL
# ============================================================

print("\nCalculando explicacion LIME...")

explicacion = explicador.explain_instance(
    data_row=X_caso,

    predict_fn=predecir_probabilidades,

    labels=(0, 1),

    num_features=15,

    num_samples=5000
)

print("Explicacion calculada correctamente.")

# ============================================================
# 9. EXTRAER EXPLICACION DE LA CLASE SIN INTERNET
# ============================================================

explicacion_lista = explicacion.as_list(
    label=0
)

tabla_lime = pd.DataFrame(
    explicacion_lista,
    columns=[
        "Caracteristica",
        "Peso_LIME"
    ]
)

tabla_lime["Direccion"] = np.where(
    tabla_lime["Peso_LIME"] > 0,
    "Favorece la clase sin Internet",
    "Favorece la clase con Internet"
)

tabla_lime = tabla_lime.sort_values(
    "Peso_LIME",
    key=lambda x: x.abs(),
    ascending=False
)

print("\nEXPLICACION LIME: CLASE SIN INTERNET")

print(
    tabla_lime.to_string(index=False)
)

tabla_lime.to_csv(
    TABLAS / "explicacion_lime_individual.csv",
    index=False,
    encoding="utf-8-sig"
)

# ============================================================
# 10. GRAFICO DE EXPLICACION LIME
# ============================================================

print("\nGenerando grafico LIME...")

fig = explicacion.as_pyplot_figure(
    label=0
)

plt.title(
    "Explicacion individual LIME - Sin Internet",
    fontsize=13,
    fontweight="bold"
)

plt.tight_layout()

plt.savefig(
    GRAFICOS / "07_lime_explicacion_individual.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)

# ============================================================
# 11. GUARDAR EXPLICACION HTML
# ============================================================

explicacion.save_to_file(
    str(
        EXPLICACIONES /
        "explicacion_lime_individual.html"
    )
)

# ============================================================
# 12. INFORMACION DE LA PREDICCION
# ============================================================

probabilidades = modelo.predict_proba(
    X_test.iloc[[caso]]
)[0]

informacion = pd.DataFrame({
    "Indicador": [
        "Observacion",
        "Clase real",
        "Clase predicha",
        "Probabilidad sin Internet",
        "Probabilidad con Internet",
        "Cantidad de variables explicadas"
    ],

    "Resultado": [
        caso,
        int(y_test.iloc[caso]),
        int(predicciones["Predicho"].iloc[caso]),
        probabilidades[0],
        probabilidades[1],
        len(tabla_lime)
    ]
})

informacion.to_csv(
    TABLAS / "caso_individual_lime.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\nINFORMACION DEL CASO")

print(
    informacion.to_string(index=False)
)

# ============================================================
# 13. FINALIZACION
# ============================================================

print("\n" + "=" * 70)
print("INTERPRETABILIDAD LIME FINALIZADA")
print("=" * 70)

print("\nTABLAS GENERADAS:")

print("- explicacion_lime_individual.csv")
print("- caso_individual_lime.csv")

print("\nGRAFICOS GENERADOS:")

print("- 07_lime_explicacion_individual.png")

print("\nEXPLICACION HTML:")

print("- explicacion_lime_individual.html")

print("\nUBICACION:")
print(EXPLICACIONES)

print("\nPROCESO FINALIZADO CORRECTAMENTE")