import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np

# 1. Importar los datos
# Lee el archivo CSV en un DataFrame de pandas
df = pd.read_csv('medical_examination.csv')

# 2. Añadir la columna 'overweight'
# Calcula el BMI (Índice de Masa Corporal)
bmi = df['weight'] / (df['height'] / 100) ** 2
# Asigna 1 si BMI > 25 (sobrepeso), 0 en caso contrario
df['overweight'] = bmi.apply(lambda x: 1 if x > 25 else 0)

# 3. Normalizar los datos
# Si el valor es 1 (normal), cambiarlo a 0 (bueno).
# Si el valor es > 1 (anormal), cambiarlo a 1 (malo).
df['cholesterol'] = df['cholesterol'].apply(lambda x: 0 if x == 1 else 1)
df['gluc'] = df['gluc'].apply(lambda x: 0 if x == 1 else 1)

# 4. Definir la función para dibujar el Gráfico Categórico
def draw_cat_plot():
    # 5. Crear DataFrame para el cat plot usando pd.melt
    # 'value_vars' son las columnas que queremos "desplegar" (unpivot)
    # 'id_vars' son las columnas que queremos mantener como identificadores
    df_cat = pd.melt(df, id_vars=['cardio'], value_vars=['cholesterol', 'gluc', 'smoke', 'alco', 'active', 'overweight'])

    # 6. Agrupar y reformatear los datos
    # Contamos las ocurrencias de cada combinación
    # Renombramos la columna resultante a 'total'
    df_cat = df_cat.groupby(['cardio', 'variable', 'value']).size().reset_index(name='total')
    
    # 7. Dibujar el catplot usando sns.catplot()
    # kind='bar' crea un gráfico de barras
    # col='cardio' divide el gráfico en dos (para cardio=0 y cardio=1)
    # hue='value' colorea las barras según el valor (0 o 1)
    g = sns.catplot(
        x='variable', 
        y='total', 
        hue='value', 
        col='cardio', 
        data=df_cat, 
        kind='bar',
        height=5, # Altura de cada gráfico
        aspect=1  # Relación de aspecto
    )

    # 8. Obtener la figura del gráfico (matplotlib figure)
    fig = g.fig

    # 9. No modificar las siguientes dos líneas
    fig.savefig('catplot.png')
    return fig


# 10. Definir la función para dibujar el Mapa de Calor
def draw_heat_map():
    # 11. Limpiar los datos (df_heat)
    df_heat = df[
        (df['ap_lo'] <= df['ap_hi']) &  # Presión diastólica <= sistólica
        (df['height'] >= df['height'].quantile(0.025)) & # Altura >= percentil 2.5
        (df['height'] <= df['height'].quantile(0.975)) & # Altura <= percentil 97.5
        (df['weight'] >= df['weight'].quantile(0.025)) & # Peso >= percentil 2.5
        (df['weight'] <= df['weight'].quantile(0.975))  # Peso <= percentil 97.5
    ]

    # 12. Calcular la matriz de correlación
    corr = df_heat.corr()

    # 13. Generar una máscara para el triángulo superior
    # np.triu crea una matriz de unos (True) en el triángulo superior
    mask = np.triu(np.ones_like(corr, dtype=bool))

    # 14. Configurar la figura de matplotlib
    fig, ax = plt.subplots(figsize=(12, 10)) # Ajusta el tamaño de la figura

    # 15. Dibujar el mapa de calor (heatmap) con seaborn
    sns.heatmap(
        corr,           # Matriz de correlación
        mask=mask,      # Aplicar la máscara para ocultar el triángulo superior
        annot=True,     # Mostrar los valores numéricos en cada celda
        fmt='.1f',      # Formatear los números a 1 decimal
        vmax=.3,        # Límite superior de la barra de color
        vmin=-.1,       # Límite inferior de la barra de color
        center=0,       # Centrar la barra de color en 0
        square=True,    # Forzar que las celdas sean cuadradas
        linewidths=.5,  # Ancho de línea entre celdas
        cbar_kws={'shrink': .5}, # Opciones de la barra de color
        ax=ax           # Dibujar en el eje 'ax' que creamos
    )

    # 16. No modificar las siguientes dos líneas
    fig.savefig('heatmap.png')
    return fig