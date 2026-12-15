import matplotlib.pyplot as plt
import matplotlib.transforms as mtransforms
from datetime import date
import pandas as pd
import numpy as np

df_turb = pd.read_excel(r"C:\Users\ps22225\OneDrive - Petros\Documentos\GRC-GR\risco-sistemico\novo\data\final\indice_turbulencia-2025.03.14.xlsx")
df_turb.set_index('Data', inplace=True)
print(df_turb)

def create_turbulence_graph(df_turb):
    # Criando gráfico
    fig, ax = plt.subplots(figsize=(12,6))
    trans = mtransforms.blended_transform_factory(ax.transData, ax.transAxes)
    threshold = np.quantile(df_turb['Turbulência'].dropna(), 0.75)
    plt.title(f"Índice de Turbulência, Valor Crítico = {threshold}", fontsize=14)
    ax.plot(df_turb.index, df_turb['Turbulência'], c='black', label='Índice de Turbulência')
    plt.xlabel('Data')
    plt.ylabel('u.a.')
    plt.grid(which='both')

    # Alterando a escala do eixo y para 1 a 7
    ax.set_ylim(ax.get_ylim())

    # Removendo grids
    ax.grid(False)

    ax.fill_between(df_turb.index, 0, 8, color='r', where=df_turb['Turbulência'] > threshold, alpha=0.25, transform=trans, label='Valor Crítico para Índice de Turbulência')
    plt.legend(loc=2)
    plt.savefig('indice_turbulencia-2025.03.14.png')

# Supondo que df_turb já está disponível
create_turbulence_graph(df_turb)