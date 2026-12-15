# -*- coding: utf-8 -*-
"""
exporta_powerbi.py - Monta a base limpa para o Power BI (pagina "Macro Brasil").

Le o Excel mais recente gerado pelo atualiza_risco.py (atualizacao\\saida\\risco_sistemico_recalculado-*.xlsx)
e grava  atualizacao\\powerbi\\risco_sistemico_macro_brasil.xlsx  com as abas:
  Serie        uma linha por mes (historico original + meses recalculados), com regra, faixas e nota
  Componentes  modelo, Turbulencia, Absorcao e soma ponderada dos meses recalculados
  Parametros   pesos, limite de 45%, faixas do semaforo, fontes e data de geracao
  Pendencias   decisoes metodologicas em aberto (para o relatorio e a apresentacao)
  Nao_calculados  meses que ainda nao puderam ser calculados e o motivo

Nao altera nenhum arquivo existente, nao baixa nada e nao grava no F: nem no SQL Server.

Como rodar (da pasta raiz do projeto):
  .venv311\\Scripts\\python.exe src\\models\\exporta_powerbi.py
  .venv311\\Scripts\\python.exe src\\models\\exporta_powerbi.py caminho\\do\\arquivo.xlsx   (para escolher outro arquivo)
"""
import sys
import warnings
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")


def acha_raiz():
    p = Path(__file__).resolve().parent
    for cand in [p] + list(p.parents):
        if (cand / "pickle").is_dir() and (cand / "data").is_dir():
            return cand
    return Path.cwd()


RAIZ = acha_raiz()
SAIDA = RAIZ / "atualizacao" / "saida"
DESTINO = RAIZ / "atualizacao" / "powerbi"

# Parametros da ponderacao (mesma conta do _modelo_final original)
_A = np.array([[0.031610, 0.398111, 0.053686],
               [0.016751, 0.085835, 0.534042],
               [0.105641, 0.301298, 0.187660]])
PESOS = np.linalg.solve(_A, np.array([0.55, 0.55, 0.55]))

PENDENCIAS = [
    ("Serie de imoveis", "Codigo original usa SGS 28443 (trimestral, parou em jul/2024). Teste com SGS 21340 (IVG-R, mensal). "
     "Em jan/2025 nenhuma das duas reproduz o valor publicado (47,01).", "Alta",
     "Definir com a Julia e a chefia qual serie e a oficial"),
    ("Pesos da ponderacao", "Codigo resolve pesos de 0,156 (modelo), 1,258 (Turbulencia) e 0,823 (Absorcao), com teto de 100%. "
     "O documento fala em 39,3%, 42,5% e 18,2%.", "Alta", "Definir qual e o oficial"),
    ("Faixas do semaforo", "Codigo: verde ate 65%, amarelo 65-80%, vermelho acima de 80%. Documento: 50% e 65%.", "Alta",
     "Definir faixas oficiais; a pagina traz as duas versoes"),
    ("Regra de combinacao em 45%", "Acima de 45% vale so a probabilidade do modelo; abaixo, a soma ponderada. "
     "Isso cria saltos que nao vem da economia (ex.: nov/2025 e mar a mai/2026).", "Alta", "Item da revisao do modelo"),
    ("Variavel descontinuada (SGS 23063)", "Taxa de rolagem de emprestimos diretos, descontinuada pelo BC. "
     "Ultimo valor mantido nos meses sem dado. Impacto medido: ate 1 ponto percentual.", "Media", "Validar premissa"),
    ("Defasagem do IVG-R", "A Turbulencia e a Absorcao so podem ser calculadas ate o ultimo mes publicado do IVG-R.", "Media",
     "Atualizar quando o BC publicar os meses seguintes"),
    ("Meses de referencia vs. serie original", "Jan/2025 e mar/2025 divergem do original (hipotese: revisao de dados do BC).", "Baixa",
     "Registrar como limitacao"),
    ("Rotulo de recessao", "A base de recessao termina em fev/2025. Nao afeta o valor do indicador (modelo so aplicado), "
     "mas limita qualquer retreino.", "Media", "Item da revisao do modelo"),
]


def acha_arquivo():
    if len(sys.argv) > 1:
        return Path(sys.argv[1])
    cand = sorted(SAIDA.glob("risco_sistemico_recalculado-*.xlsx"), key=lambda p: p.stat().st_mtime)
    if not cand:
        raise RuntimeError("Nao achei nenhum 'risco_sistemico_recalculado-*.xlsx' em %s. Rode antes o atualiza_risco.py (comando rodar)." % SAIDA)
    return cand[-1]


def faixa(v, corte1, corte2):
    if pd.isna(v):
        return None
    return "Baixa" if v < corte1 else ("Media" if v < corte2 else "Alta")


def main():
    arq = acha_arquivo()
    print("Lendo:", arq.name)
    serie = pd.read_excel(arq, sheet_name="serie")
    comp = pd.read_excel(arq, sheet_name="componentes")
    nao = pd.read_excel(arq, sheet_name="meses_nao_calculados")
    for df in (serie, comp, nao):
        if "Data" in df.columns:
            df["Data"] = pd.to_datetime(df["Data"])

    base = serie[["Data", "Probabilidade_final", "Origem", "Probabilidade_original", "Probabilidade_recalculada"]].copy()
    cols = ["Data", "prob_modelo_pct", "turbulencia_scalada", "absorcao_scalada", "ponderada_pct", "regra_usada",
            "n_variaveis_preenchidas", "emprestimos_congelado"]
    base = base.merge(comp[cols], on="Data", how="left")

    out = pd.DataFrame()
    out["Data"] = base["Data"].dt.date
    out["Ano"] = base["Data"].dt.year
    out["Probabilidade_pct"] = base["Probabilidade_final"].round(2)
    out["Fonte"] = np.where(base["Origem"] == "original", "Serie original publicada", "Recalculado")
    out["Probabilidade_recalculada_pct"] = base["Probabilidade_recalculada"].round(2)

    def regra(r):
        if pd.isna(r):
            return "Serie original publicada"
        return "Somente modelo (prob. > 45%)" if str(r).startswith("so o modelo") else "Ponderada (3 componentes)"
    out["Regra"] = base["regra_usada"].map(regra)
    out["Prob_modelo_pct"] = base["prob_modelo_pct"].round(2)
    out["Turbulencia_escalada"] = base["turbulencia_scalada"].round(3)
    out["Absorcao_escalada"] = base["absorcao_scalada"].round(3)
    out["Ponderada_pct"] = base["ponderada_pct"].round(2)
    out["Faixa_codigo_65_80"] = base["Probabilidade_final"].map(lambda v: faixa(v, 65, 80))
    out["Faixa_documento_50_65"] = base["Probabilidade_final"].map(lambda v: faixa(v, 50, 65))

    def nota(r):
        notas = []
        if r["Fonte"] == "Recalculado":
            if bool(r["emprestimos_congelado"]):
                notas.append("Variavel descontinuada (SGS 23063) mantida no ultimo valor")
            n = r["n_variaveis_preenchidas"]
            if pd.notna(n) and n > 1:
                notas.append("%d variaveis estimadas por media movel" % int(n))
        return "; ".join(notas) if notas else ""
    tmp = out.copy()
    tmp["emprestimos_congelado"] = base["emprestimos_congelado"].fillna(False)
    tmp["n_variaveis_preenchidas"] = base["n_variaveis_preenchidas"]
    out["Nota"] = tmp.apply(nota, axis=1)
    out = out.sort_values("Data").reset_index(drop=True)

    ultimo = out["Data"].max()
    param = pd.DataFrame([
        ("Gerado em", datetime.now().strftime("%Y-%m-%d %H:%M")),
        ("Arquivo de origem", arq.name),
        ("Ultimo mes da serie", pd.Timestamp(ultimo).strftime("%Y-%m")),
        ("Peso do modelo (codigo)", round(float(PESOS[0]), 4)),
        ("Peso da Turbulencia (codigo)", round(float(PESOS[1]), 4)),
        ("Peso da Absorcao (codigo)", round(float(PESOS[2]), 4)),
        ("Limite do modelo (regra)", "45%"),
        ("Teto do indicador", "100%"),
        ("Faixas do codigo", "Baixa < 65% | Media 65-80% | Alta >= 80%"),
        ("Faixas do documento (pendente)", "Baixa < 50% | Media 50-65% | Alta >= 65%"),
        ("Modelo", "Random Forest (rf_retreino_dez24.pkl), aplicado sem retreino"),
        ("Fontes", "Banco Central (SGS), Yahoo Finance, planilhas do projeto"),
    ], columns=["Parametro", "Valor"])
    pend = pd.DataFrame(PENDENCIAS, columns=["Tema", "Situacao", "Prioridade", "Proximo_passo"])

    DESTINO.mkdir(parents=True, exist_ok=True)
    destino = DESTINO / "risco_sistemico_macro_brasil.xlsx"
    try:
        w = pd.ExcelWriter(destino)
    except PermissionError:
        destino = DESTINO / ("risco_sistemico_macro_brasil_%s.xlsx" % datetime.now().strftime("%H%M"))
        w = pd.ExcelWriter(destino)
    with w:
        out.to_excel(w, sheet_name="Serie", index=False)
        comp_out = comp.copy()
        comp_out["Data"] = comp_out["Data"].dt.date
        comp_out.to_excel(w, sheet_name="Componentes", index=False)
        param.to_excel(w, sheet_name="Parametros", index=False)
        pend.to_excel(w, sheet_name="Pendencias", index=False)
        nao_out = nao.copy()
        if "Data" in nao_out.columns:
            nao_out["Data"] = nao_out["Data"].dt.date
        nao_out.to_excel(w, sheet_name="Nao_calculados", index=False)

    print("\nLinhas na aba Serie: %d (de %s a %s)" % (len(out), out["Data"].min(), out["Data"].max()))
    print("Meses por fonte:", out["Fonte"].value_counts().to_dict())
    pd.set_option("display.width", 250)
    print("\nULTIMOS 8 MESES")
    print(out[["Data", "Probabilidade_pct", "Fonte", "Regra", "Faixa_codigo_65_80", "Faixa_documento_50_65"]].tail(8).to_string(index=False))
    print("\nArquivo gerado:", destino)
    print("Pronto. Copie TODO este texto e cole na conversa.")


if __name__ == "__main__":
    try:
        main()
    except RuntimeError as e:
        print("\nPAROU:", e)
        sys.exit(1)
