# app.py
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# =========================
# Título do App
# =========================
st.title("Dashboard de Análise de Lead Time Setorial")
st.write("App interativo otimizado para visualizar e analisar os dados de Lead Time.")

# =========================
# Upload de CSV ou leitura direta
# =========================
st.header("Carregar dados")
uploaded_file = st.file_uploader("Escolha um arquivo CSV", type="csv")

@st.cache_data(show_spinner=True)
def carregar_dados(uploaded_file):
    if uploaded_file:
        return pd.read_csv(uploaded_file, encoding="utf-8", sep=",", decimal=".")
    else:
        return pd.read_csv("Lead_Time_setorial_2.csv", encoding="utf-8", sep=";", decimal=",")

df_final = carregar_dados(uploaded_file)

# Mostrar dados
st.subheader("Visualização dos Dados Originais")
st.dataframe(df_final.head(10))

# =========================
# Funções de tratamento (com cache)
# =========================
@st.cache_data(show_spinner=True)
def tratar_por_modelo(df):
    df_tratado = df.copy()
    colunas_setores = df.columns[2:459]

    for modelo in df_tratado["Modelo"].unique():
        mask = df_tratado["Modelo"] == modelo
        df_modelo = df_tratado.loc[mask, colunas_setores]

        for col in colunas_setores:
            serie = df_modelo[col].dropna()
            if len(serie) == 0:
                continue
            media = serie.mean()
            q3 = serie.quantile(0.75)
            cond = df_tratado.loc[mask, col] > q3
            df_tratado.loc[mask & cond, col] = media

    return df_tratado

@st.cache_data(show_spinner=True)
def corrigir_outliers(df):
    df_corrigido = df.copy()
    colunas = df_corrigido.columns[2:459]

    for col in colunas:
        valores = pd.to_numeric(df_corrigido[col], errors="coerce")
        q3 = valores.quantile(0.75)
        iqr = q3 - valores.quantile(0.25)
        limite = q3 + 1.5 * iqr
        df_corrigido.loc[valores > limite, col] = q3
    return df_corrigido

# =========================
# Processamento (feito só uma vez)
# =========================
st.info("⏳ Processando datasets... (isso será cacheado)")

df_tratado = tratar_por_modelo(df_final)
df_corrigido_q3 = corrigir_outliers(df_tratado)

st.success("✅ Dados processados e armazenados em cache!")

# =========================
# Visualizações
# =========================
st.subheader("📊 Comparativo Antes x Depois da Correção de Outliers")

colunas_valores = df_final.columns[2:]
linha_selecionada = st.selectbox(
    "Escolha a linha do produto:",
    options=df_final.index,
    format_func=lambda x: f"Linha {x} - {df_final.loc[x, 'Ordem de produção']}"
)

valores_antes = pd.to_numeric(df_final.loc[linha_selecionada, colunas_valores], errors="coerce").dropna()
valores_depois = pd.to_numeric(df_corrigido_q3.loc[linha_selecionada, colunas_valores], errors="coerce").dropna()

x = range(1, len(valores_antes) + 1)
fig, ax = plt.subplots(figsize=(12, 6))
ax.plot(x, valores_antes.values, "o-", color="blue", label="Antes da Correção")
ax.plot(x, valores_depois.values, "o-", color="green", label="Depois da Correção")
ax.set_title(f"Comparativo - Linha {linha_selecionada} ({df_final.loc[linha_selecionada, 'Ordem de produção']})")
ax.set_xlabel("Setores")
ax.set_ylabel("Lead Time (horas)")
ax.grid(True)
ax.legend()
ax.set_xticks(list(x))
ax.set_xticklabels(valores_antes.index, rotation=45)
plt.tight_layout()
st.pyplot(fig)

# =========================
# Exibir DataFrames prontos (consultar)
# =========================
st.header("🔍 Consultar DataFrames Processados")
opcao = st.radio("Escolha qual DataFrame visualizar:", ["Original (df_final)", "Tratado (df_tratado)", "Corrigido (df_corrigido_q3)"])

if opcao == "Original (df_final)":
    st.dataframe(df_final.head(50))
elif opcao == "Tratado (df_tratado)":
    st.dataframe(df_tratado.head(50))
else:
    st.dataframe(df_corrigido_q3.head(50))
