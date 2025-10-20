#%%
import pandas as pd
import re

# --- 1. Cargar archivo Excel ---
df = pd.read_excel("TiFull.xlsx")

# --- 2. Fusionar las columnas Ti Intervencion 1 a 5 ---
cols_interv = [f"Ti Intervencion {i}" for i in range(1, 6)]
df["Intervenciones_fusionadas"] = df[cols_interv].astype(str).apply(lambda x: ' '.join(x), axis=1)

# Pasar todo a minúsculas para simplificar búsquedas
df["texto_fusionado"] = df["Intervenciones_fusionadas"].str.lower()

# --- 3. Detectar patrones de texto (sin distinguir mayúsculas/minúsculas) ---

# Función auxiliar para búsqueda flexible
def contiene(texto, patrones):
    return any(re.search(p, texto) for p in patrones)

# Definición de patrones por categoría
patrones = {
    "Terapia_Sonido": [r"sonido", r"sonora", r"trac", r"\bir\b"],  # \b para evitar que 'irritado' cuente
    "Hiperacusia": [r"hiperacusia"],
    #"Inhibicion_Residual": [r"inhibici", r"\bir\b"],
    #"TRAC": [r"trac", r"resincroniz"],
    "Salud_Mental": [r"mental", r"\bpsi"],
    #"Prioridad_Salud_Mental": [r"mental.*(priorit|urgen)", r"psi.*(priorit|urgen)", r"(priorit|urgen).*mental", r"(priorit|urgen).*psi"],
    "Manejo_Hipoacusia": [r"hipoac", r"audif"],
    "Somatosensorial": [r"kine", r"somato", r"orocervico", r"cervico"],
}

# --- 4. Aplicar búsqueda y crear columnas booleanas ---
for categoria, lista_patrones in patrones.items():
    df[categoria] = df["texto_fusionado"].apply(lambda x: contiene(x, lista_patrones))

# --- 5. Verificar resultados ---
print(df[[ "Intervenciones_fusionadas"] + list(patrones.keys())].head())

# --- 6. (opcional) Guardar resultado ---
df.to_excel("TiFull_procesado.xlsx", index=False)

import numpy as np

# --- 1. Información general ---
n_total = len(df)
print(f"Total de filas (pacientes): {n_total}")

# --- 2. Rango temporal basado en la columna Fecha ---
df["Fecha"] = pd.to_datetime(df["Fecha"], errors='coerce')
fecha_inicio = df["Fecha"].min()
fecha_final = df["Fecha"].max()
tiempo_total = fecha_final - fecha_inicio

print(f"\nRango temporal:")
print(f" - Fecha inicial: {fecha_inicio.date()}")
print(f" - Fecha final:   {fecha_final.date()}")
print(f" - Duración total: {tiempo_total.days} días")

# --- 3. Estadísticos descriptivos de Edad ---
edad_media = df["Edad"].mean()
edad_mediana = df["Edad"].median()
edad_min = df["Edad"].min()
edad_max = df["Edad"].max()
edad_rango = edad_max - edad_min
edad_std = df["Edad"].std()

print(f"\nEdad (años):")
print(f" - Media: {edad_media:.2f}")
print(f" - Mediana: {edad_mediana:.2f}")
print(f" - Rango: {edad_min} - {edad_max}")
print(f" - Desviación estándar: {edad_std:.2f}")

# --- 4. Porcentaje global de cada patrón (versión estable) ---
print("\nPorcentajes globales de intervenciones:")

for categoria in patrones.keys():
    # Convertir cualquier cosa a booleano
    if df[categoria].dtype != bool:
        df[categoria] = df[categoria].astype(str).str.lower().isin(["true", "1", "t", "yes"])

    porcentaje = df[categoria].mean() * 100  # mean() ya ignora NaN por defecto
    print(f" - {categoria}: {porcentaje:.1f}%")

# --- 5. Porcentajes por bloques de 10 años de edad (versión estable) ---

# Aseguramos que Edad sea numérica
df["Edad"] = pd.to_numeric(df["Edad"], errors="coerce")

# Crear los límites y etiquetas de los bloques
if df["Edad"].notna().any():
    max_edad = int(np.nanmax(df["Edad"]))
    bins = np.arange(0, max_edad + 10, 10)
    labels = [f"{i}-{i + 9}" for i in range(0, max_edad, 10)]

    df["Bloque_Edad"] = pd.cut(df["Edad"], bins=bins, right=False, labels=labels)

    # Calcular porcentajes por bloque
    tabla_bloques = (
        df.groupby("Bloque_Edad")[list(patrones.keys())]
        .mean()
        .mul(100)
        .round(1)
    )

    print("\nPorcentajes por bloque de edad (en %):")
    print(tabla_bloques)
else:
    print("\n⚠️ No hay datos numéricos en la columna 'Edad', no se pueden calcular los bloques.")

# Calcular porcentajes por bloque
tabla_bloques = (
    df.groupby("Bloque_Edad")[list(patrones.keys())]
    .mean()
    .mul(100)
    .round(1)
)

print("\nPorcentajes por bloque de edad (en %):")
print(tabla_bloques)

# --- 6. (Opcional) Exportar resumen a Excel ---
with pd.ExcelWriter("Resumen_TiFull.xlsx") as writer:
    df.describe(include='all').to_excel(writer, sheet_name="Resumen_general")
    tabla_bloques.to_excel(writer, sheet_name="Porcentajes_por_edad")


import seaborn as sns
import matplotlib.pyplot as plt

# Calcular matriz de co-ocurrencias
matriz = df[list(patrones.keys())].astype(int).T.dot(df[list(patrones.keys())].astype(int))

plt.figure(figsize=(8,6))
sns.heatmap(matriz, annot=True, cmap="Blues", fmt="d")
plt.title("Co-ocurrencias entre patrones de intervención")
plt.tight_layout()
plt.show()

# Crear una etiqueta resumen de combinaciones
df["Combinacion"] = df[list(patrones.keys())].apply(
    lambda x: ', '.join(x.index[x == True]), axis=1
)


# Contar combinaciones más frecuentes
comb_freq = df["Combinacion"].value_counts().head(10)

plt.figure(figsize=(8,4))
sns.barplot(y=comb_freq.index, x=comb_freq.values, color="steelblue")
plt.xlabel("Número de pacientes")
plt.ylabel("Combinación de patrones")
plt.title("Combinaciones más frecuentes de intervenciones")
plt.tight_layout()
plt.show()

sns.clustermap(
    df[list(patrones.keys())].astype(int),
    cmap="Greens",
    figsize=(12,18),
    metric="jaccard",
    method="single"
)
plt.suptitle("Agrupamiento jerárquico de pacientes según intervenciones", y=1.02)
plt.show()

from sklearn.decomposition import PCA

X = df[list(patrones.keys())].astype(int)
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X)

plt.figure(figsize=(6,6))
plt.scatter(X_pca[:,0], X_pca[:,1], alpha=0.6)
plt.xlabel("Componente 1")
plt.ylabel("Componente 2")
plt.title("Distribución de pacientes según intervenciones (PCA)")
plt.show()

