
# Bibliotecas matemáticas e científicas
import numpy as np              # Cálculos matemáticos e arrays
import scipy                   # Cálculos científicos mais avançados (estatística, integração, etc.)

# Bibliotecas para análise de dados e tabelas
import pandas as pd            # Análise e manipulação de dados em tabelas (DataFrames)

# Bibliotecas para visualização de dados (gráficos)
import matplotlib.pyplot as plt    # Criação de gráficos básicos (linha, barras, pizza, etc.)
import seaborn as sns              # Gráficos estatísticos com visual mais bonito e intuitivo
import plotly.express as px         # Visualizações interativas com Plotly
import plotly.graph_objects as go   # Visualizações customizadas com Plotly

# Se for usar estatísticas descritivas e inferenciais
import statsmodels.api as sm       # Modelos estatísticos e análise de regressão (regressão, ANOVA, etc.)
import sklearn                     # Machine learning e análise de dados (scikit-learn)
import statsmodels.formula.api as smf  # Interface de fórmula tipo R (ex: 'y ~ x1 + x2')

# Visualizações estilo ggplot2 (R)
from plotnine import ggplot, aes, geom_line, geom_point, geom_bar, theme_minimal  # ggplot para Python

# ==================================================
# 1️⃣ Montar o Google Drive
# ==================================================
from google.colab import drive
drive.mount('/content/drive')

# ==================================================
# 2️⃣ Definir o caminho completo do arquivo CSV
# ==================================================
# 👉 Ajuste o caminho conforme a localização real do arquivo no seu Drive
caminho_csv = '/content/drive/My Drive/Lead_Time_setorial_04-09-25.csv'

# ==================================================
# 3️⃣ Ler o CSV em um DataFrame pandas
# ==================================================


df = pd.read_csv(caminho_csv)

df_leadtime = df[['Ordem de produção', 'Modelo', 'Setor', 'Leadtime real horas']]

#print(df_leadtime.info)

df_leadtime.head(4)

# === 2. Pivotar acumulando em listas (mantém todos os valores) ===
df_pivot = df_leadtime.pivot_table(
    index=["Ordem de produção", "Modelo"],
    columns="Setor",
    values="Leadtime real horas",
    aggfunc=lambda x: list(x)   # todas as ocorrências vão para lista
)

# === 3. Expandir listas em colunas extras (_2, _3, ...) ===
df_expanded = pd.DataFrame(index=df_pivot.index)

for col in df_pivot.columns:
    max_len = df_pivot[col].dropna().map(len).max() if df_pivot[col].notna().any() else 0
    for i in range(max_len):
        new_col = f"{col}_{i+1}" if i > 0 else str(col)
        df_expanded[new_col] = df_pivot[col].map(
            lambda x: x[i] if isinstance(x, list) and len(x) > i else None
        )

# === 4. Resetar índice final ===
df_final = df_expanded.reset_index()

# Converter colunas em string, preservando NaN
df_final["Modelo"] = df_final["Modelo"].apply(
    lambda x: str(x) if pd.notna(x) else np.nan
)

df_final["Ordem de produção"] = df_final["Ordem de produção"].apply(
    lambda x: str(x) if pd.notna(x) else np.nan
)

df_final.head(10)

"""### **Visualizando, como é o fluxo produtivo do primeiro produto do dataset ("000IA"), correspondente ao modelo "79904374" na linha "0", o grafico deve mostrar cada setor por onde passa o produto, tambem mostra o *lead time* por cada setor para esse produto.**.
### **E feito o mesmo para o produto na linha "20" e na ultima linha "18062".**
"""

# Seleciona as colunas de interesse (ignora "Ordem de produção" e "Modelo")
colunas_valores = df_final.columns[2:459]

# Pega a linha 0 dessas colunas
valores = df_final.loc[0, colunas_valores]

# Converte para numérico (transforma textos em NaN) e descarta NaN
valores = pd.to_numeric(valores, errors="coerce").dropna()

# Criar eixo X como índice numérico
x = range(1, len(valores) + 1)
y = valores.values

# Plotar gráfico de dispersão com linha
plt.figure(figsize=(10, 5))
plt.plot(x, y, color="blue", marker="o", linestyle="-")  # linha unindo os pontos
plt.title("Dispersão dos valores (linha 0)")
plt.xlabel("Colunas com valor numérico")
plt.ylabel("Valores")
plt.grid(True)

# Marcar nomes das colunas no eixo X, apenas das que têm valor numérico
plt.xticks(ticks=x, labels=valores.index, rotation=45)

plt.tight_layout()
plt.show()

# Pega a linha 20
valores = df_final.loc[20, colunas_valores]

# Converte para numérico (transforma textos em NaN) e descarta NaN
valores = pd.to_numeric(valores, errors="coerce").dropna()

# Criar eixo X como índice numérico
x = range(1, len(valores) + 1)
y = valores.values

# Plotar gráfico de dispersão com linha
plt.figure(figsize=(10, 5))
plt.plot(x, y, color="blue", marker="o", linestyle="-")  # linha unindo os pontos
plt.title("Dispersão dos valores (linha 20)")
plt.xlabel("Colunas com valor numérico")
plt.ylabel("Valores")
plt.grid(True)

# Marcar nomes das colunas no eixo X, apenas das que têm valor numérico
plt.xticks(ticks=x, labels=valores.index, rotation=45)

plt.tight_layout()
plt.show()

# Pega a linha 25519 dessas colunas
valores = df_final.loc[25519, colunas_valores]

# Converte para numérico (transforma textos em NaN) e descarta NaN
valores = pd.to_numeric(valores, errors="coerce").dropna()

# Criar eixo X como índice numérico
x = range(1, len(valores) + 1)
y = valores.values

# Plotar gráfico de dispersão com linha
plt.figure(figsize=(10, 5))
plt.plot(x, y, color="blue", marker="o", linestyle="-")  # linha unindo os pontos
plt.title("Dispersão dos valores (linha 16333)")
plt.xlabel("Colunas com valor numérico")
plt.ylabel("Valores")
plt.grid(True)

# Marcar nomes das colunas no eixo X, apenas das que têm valor numérico
plt.xticks(ticks=x, labels=valores.index, rotation=45)

plt.tight_layout()
plt.show()

"""##Filtrado por modelo: Agrupa todos os produtos por modelo para realizar análise estatístico, identifica os desvios estatisticos e normaliza outliers."""

# Selecionar as colunas de interesse (colunas 3 até 459)
colunas_setores = df_final.columns[2:459]

# Criar uma cópia para não alterar o original
df_tratado = df_final.copy()

# Loop por cada modelo
for modelo in df_tratado["Modelo"].unique():
    # Filtrar apenas as linhas desse modelo
    mask_modelo = df_tratado["Modelo"] == modelo
    df_modelo = df_tratado.loc[mask_modelo, colunas_setores]

    # Loop por cada coluna (setor)
    for col in colunas_setores:
        # Calcular estatísticas apenas para esse modelo e setor
        serie = df_modelo[col].dropna()
        if len(serie) == 0:
            continue  # pular colunas sem dados

        media = serie.mean()
        q1 = serie.quantile(0.25)
        q3 = serie.quantile(0.75)
        iqr = q3 - q1

        # Condição: valores acima de Q3 → substituir pela média
        cond_outlier = df_tratado.loc[mask_modelo, col] > q3
        df_tratado.loc[mask_modelo & cond_outlier, col] = media

print("Substituição concluída com sucesso.")

"""##Filtrado por setor: Agrupa cada setor para realizar análise estatístico, identifica os desvios estatisticos e normaliza outliers.



"""

# Faz uma cópia para não alterar o original
df_corrigido_q3 = df_tratado.copy()

# Seleciona apenas as colunas numéricas (por exemplo, as 2 a 459)
colunas_valores = df_corrigido_q3.columns[2:459]

# Loop por cada coluna numérica
for col in colunas_valores:
    # Converte para numérico e ignora erros (mantém NaN onde não for número)
    valores = pd.to_numeric(df_corrigido_q3[col], errors='coerce')

    # Calcula Q1, Q3 e IQR
    q1 = valores.quantile(0.25)
    q3 = valores.quantile(0.75)
    iqr = q3 - q1
    limite_superior = q3 + 1.5 * iqr

    # Substitui valores acima do limite por Q3
    df_corrigido_q3.loc[valores > limite_superior, col] = q3

"""## Comparação do fluxo produtivo dados recebidos e apois dos tratamentos estatistico dos dados."""

# Seleciona as colunas de interesse
colunas_valores = df_final.columns[2:459]

# === Dados da linha 25519 em cada dataset ===
valores_final = pd.to_numeric(df_final.loc[25519, colunas_valores], errors="coerce").dropna()
valores_corrigido = pd.to_numeric(df_corrigido_q3.loc[25519, colunas_valores], errors="coerce").dropna()

# Criar eixo X como índice numérico
x = range(1, len(valores_final) + 1)

# Plotar os gráficos
plt.figure(figsize=(12, 6))

# Linha do df_final (verde)
plt.plot(x, valores_final.values, color="green", marker="o", linestyle="-", alpha=0.8, label="df_final")

# Linha do df_corrigido_q3 (laranja)
plt.plot(x, valores_corrigido.values, color="orange", marker="o", linestyle="--", alpha=0.8, label="df_corrigido_q3")

# Destacar o primeiro e último ponto de cada série
plt.text(x[0], valores_final.values[0], f"{valores_final.values[0]:.2f}", color="darkgreen", fontsize=9, ha='center', va='bottom')
plt.text(x[-1], valores_final.values[-1], f"{valores_final.values[-1]:.2f}", color="darkgreen", fontsize=9, ha='center', va='bottom')

plt.text(x[0], valores_corrigido.values[0], f"{valores_corrigido.values[0]:.2f}", color="darkorange", fontsize=9, ha='center', va='bottom')
plt.text(x[-1], valores_corrigido.values[-1], f"{valores_corrigido.values[-1]:.2f}", color="darkorange", fontsize=9, ha='center', va='bottom')

# Configurações gerais
plt.xticks(ticks=x, labels=valores_final.index, rotation=45, ha="right")
plt.xlabel("Colunas com valor numérico")
plt.ylabel("Valores")
plt.title("Comparação linha 25519 - df_final vs df_corrigido_q3")
plt.grid(True, linestyle='--', alpha=0.5)
plt.legend()
plt.tight_layout()
plt.show()

"""# **Plotando os Lead Time de cada produto que passa por cada setor, em amostras de 20 por cada grafico até completar todos os setores.Exemplo: No Grafico no primeiro setor vizualizado (1001) se plota o lead time de cada um dos produtos que passoú pelo setor.**"""

# Seleciona todas as colunas de interesse (2 a 334)
colunas_valores = df_final.columns[2:459]

# Tamanho de cada bloco
tamanho_bloco = 20

# Gerar gráficos para cada bloco
for inicio in range(0, len(colunas_valores), tamanho_bloco):
    fim = inicio + tamanho_bloco
    bloco = colunas_valores[inicio:fim]

    plt.figure(figsize=(15, 6))

    # Plotar cada coluna do bloco
    for i, col in enumerate(bloco):
        valores_coluna = pd.to_numeric(df_final[col], errors="coerce").dropna()
        x = np.full(len(valores_coluna), i + 1)  # mesma posição no eixo X para todos os valores
        plt.scatter(x, valores_coluna, label=col, alpha=0.7)

    # Ajustar eixo X
    plt.xticks(ticks=range(1, len(bloco) + 1), labels=bloco, rotation=45)
    plt.xlabel("Colunas")
    plt.ylabel("Valores")
    plt.title(f"Valores das colunas {inicio + 2} a {min(fim + 1, len(colunas_valores)+2)}")
    plt.grid(True)
    plt.tight_layout()
    plt.show()

"""# **Plotando os Lead Time de cada produto que passa por cada setor, em amostras de 20 por cada grafico até completar todos os setores.Exemplo: No Grafico no primeiro setor vizualizado (1001) se plota o lead time de cada um dos produtos que passoú pelo setor. VALORES TRATADOS**"""

# Seleciona todas as colunas de interesse (2 a 459)
colunas_valores = df_corrigido_q3.columns[2:459]

# Tamanho de cada bloco
tamanho_bloco = 20

# Gerar gráficos para cada bloco
for inicio in range(0, len(colunas_valores), tamanho_bloco):
    fim = inicio + tamanho_bloco
    bloco = colunas_valores[inicio:fim]

    plt.figure(figsize=(15, 6))

    # Plotar cada coluna do bloco
    for i, col in enumerate(bloco):
        valores_coluna = pd.to_numeric(df_corrigido_q3[col], errors="coerce").dropna()
        x = np.full(len(valores_coluna), i + 1)  # mesma posição no eixo X para todos os valores
        plt.scatter(x, valores_coluna, alpha=0.7)  # cores padrão do matplotlib

    # Ajustar eixo X
    plt.xticks(ticks=range(1, len(bloco) + 1), labels=bloco, rotation=45)
    plt.xlabel("Colunas")
    plt.ylabel("Valores")
    plt.title(f"Valores das colunas {inicio + 2} a {min(fim + 1, len(colunas_valores)+2)} - df_corrigido_q3")
    plt.grid(True)
    plt.tight_layout()
    plt.show()

"""# **Quantificando por quantos setores passa cada produto.**"""

# Seleciona as colunas de interesse (ignora "Ordem de produção" e "Modelo")
colunas_valores = df_corrigido_q3.columns[2:459]

# Converter tudo para numérico de uma vez
df_corrigido_num = df_corrigido_q3[colunas_valores].apply(pd.to_numeric, errors="coerce")

# Converte para numérico (substitui textos por NaN)
pivot_corrigido_num = df_corrigido_q3[colunas_valores].apply(pd.to_numeric, errors="coerce")

# Conta os valores não nulos em cada linha
df_corrigido_q3["Quantidades_setores"] = df_corrigido_num.notna().sum(axis=1)

# Seleciona as colunas que representam os setores
setor_cols = df_corrigido_q3.columns[2:458]

# Criar a soma linha a linha
df_corrigido_q3["LeadTime_Produto"] = df_corrigido_q3[setor_cols].sum(axis=1)

# Calcula a média total do LeadTime_Produto por Modelo
df_corrigido_q3["Media_LeadTime_Modelo"] = df_corrigido_q3.groupby("Modelo")["LeadTime_Produto"].transform("mean")

# pega do índice 2 (terceira coluna) até o final
setor_cols = df_corrigido_q3.columns[2:459]

# cria a coluna com o valor do maior lead time
df_corrigido_q3["Maior_leadTime_setor"] = df_corrigido_q3[setor_cols].max(axis=1)

# encontra o setor com maior lead time em cada produto
df_corrigido_q3["Setor_maior_leadTime_produto"] = df_corrigido_q3[setor_cols].idxmax(axis=1)

# Desvio padrão
df_corrigido_q3["Desv_pad_LeadTime_Modelo"] = df_corrigido_q3.groupby("Modelo")["LeadTime_Produto"].transform("std")

# IQR
def iqr(x):
    return x.quantile(0.75) - x.quantile(0.25)

df_corrigido_q3["IQR_LeadTime_Modelo"] = df_corrigido_q3.groupby("Modelo")["LeadTime_Produto"].transform(iqr)

# Amplitude (max - min)
df_corrigido_q3["Amplitude_LeadTime_Modelo"] = df_corrigido_q3.groupby("Modelo")["LeadTime_Produto"].transform(lambda x: x.max() - x.min())

# Coeficiente de variação
df_corrigido_q3["Coef_variacao_LeadTime_Modelo"] = df_corrigido_q3["Desv_pad_LeadTime_Modelo"] / df_corrigido_q3.groupby("Modelo")["LeadTime_Produto"].transform("mean")

df_corrigido_q3.head()

# Ordena pelo tempo médio
df_plot = df_corrigido_q3.sort_values("Media_LeadTime_Modelo", ascending=False)

# Obter todos os modelos únicos já ordenados
modelos_unicos = df_plot["Modelo"].unique().tolist()

# Define o tamanho do bloco
n_modelos_por_grafico = 10  # blocos de 10 modelos

# Dividir em blocos de 10 e plotar
for i in range(0, len(modelos_unicos), n_modelos_por_grafico):
    modelos_bloco = modelos_unicos[i:i+n_modelos_por_grafico]

    # Criar uma cópia para evitar SettingWithCopyWarning
    df_bloco = df_plot[df_plot["Modelo"].isin(modelos_bloco)].copy()

    # Garantir a ordem correta dos modelos dentro do bloco
    df_bloco["Modelo"] = pd.Categorical(df_bloco["Modelo"], categories=modelos_bloco, ordered=True)
    df_bloco = df_bloco.sort_values("Modelo")

    plt.figure(figsize=(12,6))
    plt.bar(df_bloco["Modelo"], df_bloco["Media_LeadTime_Modelo"], color="green")

    plt.xlabel("Modelo")
    plt.ylabel("Media_LeadTime_Modelo")
    plt.title(f"Tempo médio por Modelo (bloco {i//n_modelos_por_grafico + 1})")
    plt.xticks(rotation=45)

    plt.tight_layout()
    plt.show()