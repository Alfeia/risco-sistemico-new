# -*- coding: utf-8 -*-
"""
nowcast_novembro.py - Numeros e figuras para a subsecao "Indicador de Risco de Recessao" do relatorio mensal.

Responde a tres perguntas, so com as copias locais (nao grava nada fora de atualizacao\\saida):

  1) Out/2026 e nov/2026 completos: o IVG-R (SGS 21340) so esta publicado ate o ultimo mes do cache. Para os meses
     seguintes o script calcula o escore v2 sob QUATRO cenarios para o IVG-R, todos dentro da faixa historica da serie (estavel, tendencia de 12 meses, percentis 5 e 95 das variacoes mensais)
     e mostra a FAIXA de resultados. So vale como "estimativa preliminar" se a faixa do semaforo (50/55) for a mesma em
     todos os cenarios.
  2) Somente o modelo: mostra o componente de modelo isolado de cada mes, sem faixa.
  3) Alerta da Turbulencia: regra = Turbulencia escalada >= limiar (percentil 90 dos meses SEM recessao nos proximos 6 meses,
     amostra 2005-08 a 2025-02). Mostra o status dos ultimos meses, nos cenarios e quantos meses antes alertou em 2008, 2014, 2020.

Como rodar (da pasta raiz do projeto, ambiente .venv311):
  .venv311\\Scripts\\python.exe src\\models\\nowcast_novembro.py
  .venv311\\Scripts\\python.exe src\\models\\nowcast_novembro.py --atualizar-ivgr      (tenta baixar so o IVG-R mais recente)

Precisa do atualiza_risco.py e do testes_decisoes.py na mesma pasta (src\\models).

LIMITES: o limiar do alerta sai da mesma amostra em que foi medido (otimista); so ha 2 episodios com antecedencia medida
(2008 e 2014) e 2020 nao foi captado; o escore v2 contem o modelo legado, cujo periodo de treino nao foi confirmado.
"""
import argparse
import pickle
import sys
import warnings
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import atualiza_risco as a  # noqa: E402
import testes_decisoes as td  # noqa: E402

W = (0.393, 0.425, 0.182)            # modelo, turbulencia, absorcao (documento)
FAIXA_ATENCAO, FAIXA_ALTA = 50, 55   # faixas aprovadas
IVGR = 21340
INI_REAL = pd.Timestamp("2025-10-01")


def faixa(v):
    if pd.isna(v):
        return "n/d"
    return "Baixa" if v < FAIXA_ATENCAO else ("Atencao" if v < FAIXA_ALTA else "Alta")


def blocos(y):
    out, ini, prev = [], None, None
    for t, v in y.items():
        if v == 1 and ini is None:
            ini = t
        if v != 1 and ini is not None:
            out.append((ini, prev))
            ini = None
        prev = t
    if ini is not None:
        out.append((ini, prev))
    return out


def tenta_atualizar_ivgr(bcb):
    try:
        from bcb import sgs
        x = sgs.get({"v": IVGR}, start="2025-01-01")
        novo = a.mensal(x["v"]).astype(float)
        ant = bcb[IVGR].dropna()
        if novo.index.max() > ant.index.max():
            comb = pd.concat([ant, novo[novo.index > ant.index.max()]]).sort_index()
            bcb = dict(bcb)
            bcb[IVGR] = comb
            with open(a.CACHE / "bcb_series.pkl", "wb") as f:
                pickle.dump(bcb, f)
            print("IVG-R atualizado: ultimo mes publicado agora = %s (antes %s). Copia local atualizada." %
                  (comb.index.max().strftime("%Y-%m"), ant.index.max().strftime("%Y-%m")))
        else:
            print("IVG-R sem dados novos no Banco Central. Ultimo mes publicado: %s." % ant.index.max().strftime("%Y-%m"))
    except Exception as e:  # noqa
        print("Nao consegui consultar o IVG-R agora (%s). Usando a copia local." % str(e)[:140])
    return bcb


def cenarios(serie, n):
    """Quatro caminhos para o IVG-R nos meses sem publicacao, todos dentro do que a serie ja fez (2001-2026)."""
    s = serie.dropna()
    v0 = float(s.iloc[-1])
    ref = float(s.iloc[-13]) if len(s) >= 13 else float(s.iloc[0])
    g12 = (v0 / ref) ** (1 / 12) - 1
    var = s.pct_change().dropna()
    p5, p95 = float(var.quantile(0.05)), float(var.quantile(0.95))
    cen = {
        "A. Estavel (variacao mensal de 0%)": [v0] * n,
        "B. Tendencia (media de 12 meses: %.2f%% ao mes)" % (g12 * 100): [v0 * (1 + g12) ** (i + 1) for i in range(n)],
        "C. Variacao mensal no percentil 5 historico (%.2f%% ao mes)" % (p5 * 100): [v0 * (1 + p5) ** (i + 1) for i in range(n)],
        "D. Variacao mensal no percentil 95 historico (%.2f%% ao mes)" % (p95 * 100): [v0 * (1 + p95) ** (i + 1) for i in range(n)],
    }
    return cen, (g12, p5, p95, float(var.min()), float(var.max()))


def grafico_escore(real, cen_df, caminho):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(9, 4.6))
    ax.axhspan(0, FAIXA_ATENCAO, color="#2e7d32", alpha=0.08)
    ax.axhspan(FAIXA_ATENCAO, FAIXA_ALTA, color="#f9a825", alpha=0.25)
    ax.axhspan(FAIXA_ALTA, 100, color="#c62828", alpha=0.12)
    ax.plot(real.index, real["escore"], color="#d97706", marker="o", lw=2, label="Escore completo")
    ax.plot(real.index, real["p_modelo"], color="#6b7280", marker="s", ms=4, lw=1.5, label="Somente o modelo")
    if len(cen_df):
        g = cen_df.groupby("Data")["escore"].agg(["min", "max"])
        ax.vlines(g.index, g["min"], g["max"], color="#d97706", lw=6, alpha=0.45, label="Escore: faixa dos cenarios")
    ax.axhline(FAIXA_ATENCAO, color="#b08900", ls="--", lw=1)
    ax.axhline(FAIXA_ALTA, color="#c62828", ls="--", lw=1)
    ax.set_ylim(20, 70)
    ax.set_ylabel("%")
    ax.set_title("Indicador de risco de recessão – escore v2 (faixas: 50% atenção, 55% alta)")
    ax.legend(loc="upper left", fontsize=8)
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(caminho, dpi=150)
    plt.close(fig)


def grafico_turb(ts, thr, cen_df, caminho):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(9, 4.2))
    x = ts.loc["2024-01-01":]
    ax.plot(x.index, x.values, color="#0e7c7b", marker="o", ms=3, lw=1.8, label="Turbulência (escalada)")
    ax.axhline(thr, color="#c62828", ls="--", lw=1.2, label="Limiar de alerta (%.2f)" % thr)
    if len(cen_df):
        g = cen_df.groupby("Data")["ts"].agg(["min", "max"])
        ax.vlines(g.index, g["min"], g["max"], color="#0e7c7b", lw=6, alpha=0.4, label="Faixa dos cenarios")
    ax.set_title("Índice de Turbulência e limiar de alerta")
    ax.legend(loc="upper left", fontsize=8)
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(caminho, dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description="Numeros para o relatorio mensal (escore, cenarios do IVG-R e alerta da Turbulencia)")
    ap.add_argument("--atualizar-ivgr", action="store_true", help="tenta baixar so o IVG-R mais recente do Banco Central")
    args = ap.parse_args()

    a.SERIES_ACESSORIO["Imovel"] = IVGR
    bcb, _ = a.carrega_bcb(forcar=False)
    if args.atualizar_ivgr:
        bcb = tenta_atualizar_ivgr(bcb)
    yahoo, _ = a.carrega_yahoo(forcar=False)
    d0 = a.prepara(bcb, yahoo, congelar=[a.COL_EMPRESTIMOS])
    h0 = td.historico(d0)
    prob = d0["prob"]
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)

    L = bcb[IVGR].dropna().index.max()
    ult_mercado = yahoo["^BVSP"].dropna().index.max()
    meses = [m for m in prob.index if (m > L) and (m <= ult_mercado)]
    print("NUMEROS PARA O RELATORIO MENSAL - Indicador de risco de recessao (escore v2)")
    print("Ultimo mes do IVG-R publicado: %s | ultimo mes de mercado (Yahoo): %s | meses sem IVG-R: %s" %
          (L.strftime("%Y-%m"), ult_mercado.strftime("%Y-%m"), ", ".join(m.strftime("%Y-%m") for m in meses) or "nenhum"))

    # ---------------------------------------------------------------- escore real (meses com IVG-R publicado)
    real = pd.DataFrame({"p_modelo": prob.reindex(h0.index) * 100, "ts": h0["ts"], "as": h0["as_max_jan15"]})
    real["escore"] = (W[0] * prob.reindex(h0.index) + W[1] * h0["ts"] + W[2] * h0["as_max_jan15"]) * 100
    real["faixa"] = real["escore"].map(faixa)
    real = real.loc[INI_REAL:]
    if len(real) == 0:
        print("\nPAROU: nao ha meses com escore completo a partir de %s." % INI_REAL.strftime("%Y-%m"))
        return

    # ---------------------------------------------------------------- limiar e alerta da Turbulencia
    rec = td.le_recessao()
    r = rec.reindex(prob.index).astype(float)
    y6 = r[::-1].rolling(7, min_periods=7).max()[::-1].reindex(h0.index)
    ts0 = h0["ts"]
    thr = float(ts0[y6.notna() & (y6 == 0)].quantile(0.90))
    real["alerta_turb"] = np.where(real["ts"] >= thr, "ALERTA", "-")

    # ---------------------------------------------------------------- cenarios para os meses sem IVG-R
    linhas = []
    cen_df = pd.DataFrame()
    if meses:
        cen, gstats = cenarios(bcb[IVGR], len(meses))
        ref = h0.loc[:"2024-12-01", "ar_max_jan15"]
        lo, hi = ref.min(), ref.max()
        for nome, vals in cen.items():
            ext = pd.Series(vals, index=pd.DatetimeIndex(meses))
            bcb2 = dict(bcb)
            bcb2[IVGR] = pd.concat([bcb[IVGR].dropna(), ext]).sort_index()
            d2 = a.prepara(bcb2, yahoo, congelar=[a.COL_EMPRESTIMOS])
            mf = d2["mf_full"]
            for i, M in enumerate(meses):
                res, _ = a.acessorios_mes(mf, M)
                ab = td.absorcao_mes(mf, M)
                p = float(prob.loc[M])
                if res is None or ab is None:
                    linhas.append({"Data": M, "cenario": nome, "ivgr": vals[i], "p_modelo": p * 100, "ts": np.nan, "as": np.nan, "escore": np.nan})
                    continue
                ts = float(d2["st"].transform(pd.DataFrame({"Turbulência": [res[0]]}))[0, 0])
                as_ = float((ab["ar_max_jan15"] - lo) / (hi - lo))
                linhas.append({"Data": M, "cenario": nome, "ivgr": vals[i], "p_modelo": p * 100, "ts": ts, "as": as_,
                               "escore": (W[0] * p + W[1] * ts + W[2] * as_) * 100})
        print("Variacao mensal historica do IVG-R: minima %.2f%% | percentil 5 %.2f%% | media 12m %.2f%% | percentil 95 %.2f%% | maxima %.2f%%" %
              (gstats[3] * 100, gstats[1] * 100, gstats[0] * 100, gstats[2] * 100, gstats[4] * 100))
        cen_df = pd.DataFrame(linhas)
        cen_df["faixa"] = cen_df["escore"].map(faixa)
        cen_df["alerta_turb"] = np.where(cen_df["ts"] >= thr, "ALERTA", "-")

    # ---------------------------------------------------------------- impressao
    print("\n[1] CONFERENCIA: ultimo mes com IVG-R publicado (%s) = %.1f%% (esperado, pelo teste de 14/12: set/2026 = 31,5%%)" %
          (real.index.max().strftime("%Y-%m"), real["escore"].iloc[-1]))
    print("\n[2] ESCORE v2 NOS MESES COM IVG-R PUBLICADO (pesos %.1f / %.1f / %.1f%%; faixas 50 e 55)" % tuple(100 * x for x in W))
    t = real[["p_modelo", "ts", "as", "escore", "faixa", "alerta_turb"]].copy()
    t["p_modelo"] = t["p_modelo"].round(1)
    t["ts"] = t["ts"].round(3)
    t["as"] = t["as"].round(3)
    t["escore"] = t["escore"].round(1)
    t.index = t.index.strftime("%Y-%m")
    t.columns = ["modelo_%", "turb_esc", "abs_esc", "escore_%", "faixa", "alerta_turb"]
    print(t.to_string())

    if meses:
        print("\n[3] MESES SEM IVG-R: ESCORE v2 SOB QUATRO CENARIOS PARA O IVG-R")
        for M in meses:
            sub = cen_df[cen_df["Data"] == M].copy()
            print("\n  %s  (modelo isolado = %.1f%%)" % (M.strftime("%Y-%m"), float(prob.loc[M]) * 100))
            tt = sub[["cenario", "ivgr", "ts", "as", "escore", "faixa", "alerta_turb"]].copy()
            tt["ivgr"] = tt["ivgr"].round(2)
            tt["ts"] = tt["ts"].round(3)
            tt["as"] = tt["as"].round(3)
            tt["escore"] = tt["escore"].round(1)
            print(tt.to_string(index=False))
            e = sub["escore"].dropna()
            if len(e):
                fx = sorted(set(sub["faixa"]))
                al = int((sub["alerta_turb"] == "ALERTA").sum())
                print("  -> escore de %.1f%% a %.1f%% | faixas: %s | alerta da Turbulencia em %d de %d cenarios" %
                      (e.min(), e.max(), ", ".join(fx), al, len(sub)))
                if len(fx) == 1 and fx[0] != "n/d":
                    print("  -> CRITERIO: faixa igual em todos os cenarios -> pode ir como ESTIMATIVA PRELIMINAR (faixa %s), com a faixa de valores." % fx[0])
                else:
                    print("  -> CRITERIO: faixa muda entre cenarios -> reportar n/d (modelo isolado apenas como informativo).")
    else:
        print("\n[3] Todos os meses ate %s ja tem IVG-R publicado: nao ha cenario a calcular." % ult_mercado.strftime("%Y-%m"))

    print("\n[4] ALERTA DA TURBULENCIA")
    print("  Regra: Turbulencia escalada >= %.3f (percentil 90 dos meses sem recessao nos proximos 6 meses, %s a %s)" %
          (thr, h0.index.min().strftime("%Y-%m"), "2025-02"))
    n_al12 = int((real["alerta_turb"].tail(12) == "ALERTA").sum())
    print("  Meses em alerta entre os ultimos %d meses com IVG-R: %d" % (min(12, len(real)), n_al12))
    ep_linhas = []
    for s0, e0 in blocos(rec):
        if s0 - pd.DateOffset(months=6) < h0.index.min():
            continue
        w = ts0.loc[s0 - pd.DateOffset(months=6): s0].dropna()
        al = w[w >= thr]
        if len(al) == 0:
            ep_linhas.append({"recessao_inicio": s0.strftime("%Y-%m"), "primeiro_alerta": "nao captou", "meses_de_antecedencia": np.nan})
        else:
            lead = (s0.year - al.index.min().year) * 12 + s0.month - al.index.min().month
            ep_linhas.append({"recessao_inicio": s0.strftime("%Y-%m"), "primeiro_alerta": al.index.min().strftime("%Y-%m"), "meses_de_antecedencia": lead})
    ep_df = pd.DataFrame(ep_linhas)
    print("  Antecedencia do primeiro alerta nas recessoes com historico de 6 meses (mesma amostra do limiar):")
    print(ep_df.to_string(index=False))

    # ---------------------------------------------------------------- arquivos
    a.SAIDA.mkdir(parents=True, exist_ok=True)
    carimbo = datetime.now().strftime("%Y-%m-%d_%H%M")
    arq = a.SAIDA / ("numeros_relatorio_mensal-%s.xlsx" % carimbo)
    param = pd.DataFrame([
        ("Gerado em", datetime.now().strftime("%Y-%m-%d %H:%M")),
        ("Ultimo mes do IVG-R publicado", L.strftime("%Y-%m")),
        ("Pesos modelo/turbulencia/absorcao", "%.3f / %.3f / %.3f" % W),
        ("Faixas", "Baixa < %d | Atencao %d-%d | Alta >= %d" % (FAIXA_ATENCAO, FAIXA_ATENCAO, FAIXA_ALTA, FAIXA_ALTA)),
        ("Limiar do alerta da Turbulencia (escalada)", round(thr, 4)),
        ("Regra do limiar", "percentil 90 da Turbulencia escalada nos meses sem recessao nos proximos 6 meses (2005-08 a 2025-02)"),
        ("Cenarios do IVG-R", "A estavel; B tendencia de 12 meses; C e D = variacao mensal nos percentis 5 e 95 historicos"),
        ("Criterio de uso das estimativas", "so como estimativa preliminar se a faixa for a mesma em todos os cenarios"),
    ], columns=["Parametro", "Valor"])
    with pd.ExcelWriter(arq) as w:
        real.reset_index().rename(columns={"index": "Data"}).assign(Data=lambda x: pd.to_datetime(x["Data"]).dt.date).to_excel(w, sheet_name="escore_real", index=False)
        if len(cen_df):
            cen_df.assign(Data=lambda x: x["Data"].dt.date).to_excel(w, sheet_name="cenarios_sem_ivgr", index=False)
        ep_df.to_excel(w, sheet_name="alerta_episodios", index=False)
        param.to_excel(w, sheet_name="parametros", index=False)
    png1 = a.SAIDA / ("fig_escore-%s.png" % carimbo)
    png2 = a.SAIDA / ("fig_turbulencia-%s.png" % carimbo)
    # figura 1: inclui os meses sem IVG-R apenas com o modelo (linha cinza) e a faixa dos cenarios
    modelo_all = (prob.loc[INI_REAL:ult_mercado] * 100).rename("p_modelo")
    real_plot = real[["escore"]].join(modelo_all, how="outer")
    grafico_escore(real_plot, cen_df, png1)
    grafico_turb(real["ts"], thr, cen_df, png2)
    print("\nArquivos gerados:\n  ", arq, "\n  ", png1, "\n  ", png2)
    print("Pronto. Copie TODO este texto e cole na conversa.")


if __name__ == "__main__":
    try:
        main()
    except RuntimeError as e:
        print("\nPAROU:", e)
        sys.exit(1)
