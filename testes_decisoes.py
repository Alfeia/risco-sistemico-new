# -*- coding: utf-8 -*-
"""
testes_decisoes.py - Testes prometidos ao gestor (decisoes aprovadas em 14/12/2026)

Faz tres testes de uma vez, com as copias locais (nao baixa nada, nao altera nenhum arquivo existente):

  TESTE 5 - Taxa de Absorcao: recalcula o historico com o MAIOR autovalor e a janela de 15 meses ate o mes
            (o codigo original usa eigenval[1], sem ordenar, numa janela de 14 observacoes que termina 2 meses antes)
            Criterio combinado: AUC acima de 0,6 desde 2014-08 E na serie inteira -> a Absorcao permanece; senao, sai do escore.

  TESTE 4 - Fim da regra dos 45%: compara tres combinacoes continuas
            (A) so o modelo; (B) modelo + Turbulencia (pesos do documento redistribuidos);
            (C) os tres componentes com pesos do documento (com a Absorcao corrigida).
            Criterio combinado: vale a de maior AUC desde 2014-08 E na serie inteira.

  TESTE 3 - Faixas do semaforo (50% e 65%): sensibilidade e alarmes falsos de cada combinacao em varios limites.

Como rodar (da pasta raiz do projeto, com o ambiente .venv311):
  .venv311\\Scripts\\python.exe src\\models\\testes_decisoes.py

Grava um Excel novo em atualizacao\\saida (com a hora no nome): serie da versao 2 por combinacao, AUC e faixas.

CUIDADOS (leia o resultado com eles em mente):
- Usa a serie de imoveis SGS 21340 (mensal) em todo o historico.
- Turbulencia e Absorcao sao calculadas "como se fosse hoje" em cada mes (so com dados ate aquele mes).
- O modelo (Random Forest) pode ter visto parte desse periodo no treino; o periodo de treino nao foi confirmado.
  Por isso o AUC do modelo e das combinacoes que o incluem pode ser otimista.
- O rotulo de recessao termina em fev/2025 e ha poucas recessoes: o AUC desde 2018 vem de uma unica recessao.
- O normalizador (MinMax) da Absorcao corrigida e ajustado com o historico ate 2024-12.
"""
import sys
import warnings
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import atualiza_risco as a  # noqa: E402

PESOS_DOC = (0.393, 0.425, 0.182)                      # modelo, turbulencia, absorcao (documento)
_S = PESOS_DOC[0] + PESOS_DOC[1]
PESOS_MT = (PESOS_DOC[0] / _S, PESOS_DOC[1] / _S)      # modelo + turbulencia, redistribuidos para somar 1
INI_TESTE = pd.Timestamp("2014-08-01")
LB = 15
LIMITES = (40, 45, 50, 55, 60, 65, 70)
CRITERIO_AUC_ABS = 0.6


# ----------------------------------------------------------------------------
# Rotulo de recessao
# ----------------------------------------------------------------------------
def le_recessao():
    r = pd.read_excel(a.RAW / "recessao_br.xlsx")
    col = [c for c in r.columns if c != "Data"][0]
    r["Data"] = pd.to_datetime(r["Data"])
    y = r.set_index("Data")[col].sort_index()
    return y[~y.index.duplicated(keep="last")].astype(int)


# ----------------------------------------------------------------------------
# Taxa de Absorcao: versao original e corrigida (so dados ate o mes M)
# ----------------------------------------------------------------------------
def absorcao_mes(mf, M):
    sub = mf.loc[:M]
    if len(sub) < 40 or sub.index[-1] != M:
        return None
    ret = np.log(sub / sub.shift(1))
    R = ret.dropna().values
    n = R.shape[0] - LB
    if n < 1:
        return None
    # (1) ORIGINAL: ultima janela do loop (14 observacoes que terminam 2 linhas antes da ultima), eigvals sem ordenar, indice [1]
    i = n - 1
    ev = np.real(np.linalg.eigvals(np.cov(R[i:i + LB - 1, :], rowvar=False)))
    ar_orig = ev[1] / ev.sum()
    rank_ev1 = int((ev > ev[1]).sum()) + 1                       # 1 = o autovalor [1] era o maior
    ar_max_jan_orig = ev.max() / ev.sum()                        # (2) maior autovalor, janela original
    # (3) CORRIGIDA: maior autovalor, ultimas 15 observacoes ate o proprio mes M
    ev2 = np.linalg.eigvalsh(np.cov(R[-LB:, :], rowvar=False))
    ar_max_jan15 = ev2[-1] / ev2.sum()
    return {"ar_orig": ar_orig, "rank_ev1": rank_ev1, "ar_max_jan_orig": ar_max_jan_orig, "ar_max_jan15": ar_max_jan15}


def historico(d):
    mf = d["mf_full"]
    linhas = []
    for M in mf.index:
        res, _ = a.acessorios_mes(mf, M)
        ab = absorcao_mes(mf, M)
        if res is None or ab is None:
            continue
        turb, ar_o = res
        ts = float(d["st"].transform(pd.DataFrame({"Turbulência": [turb]}))[0, 0])
        as_o = float(d["sa"].transform(pd.DataFrame({"AR": [ar_o]}))[0, 0])
        linhas.append({"Data": M, "turb": turb, "ts": ts, "ar_orig": ar_o, "as_orig": as_o,
                       "ar_confere": ab["ar_orig"], "rank_ev1": ab["rank_ev1"],
                       "ar_max_jan_orig": ab["ar_max_jan_orig"], "ar_max_jan15": ab["ar_max_jan15"]})
    if not linhas:
        raise RuntimeError("Nao consegui calcular Turbulencia/Absorcao para nenhum mes.")
    h = pd.DataFrame(linhas).set_index("Data")
    ref = h.loc[:"2024-12-01"]
    for c in ("ar_max_jan_orig", "ar_max_jan15"):
        lo, hi = ref[c].min(), ref[c].max()
        h["as_" + c[3:]] = (h[c] - lo) / (hi - lo)               # MinMax ajustado ate 2024-12 (como o scaler dez24)
    return h


# ----------------------------------------------------------------------------
# Metricas
# ----------------------------------------------------------------------------
def auc(y, s):
    from sklearn.metrics import roc_auc_score
    z = pd.concat([y, s], axis=1).dropna()
    if z.iloc[:, 0].nunique() < 2 or len(z) < 12:
        return np.nan
    return float(roc_auc_score(z.iloc[:, 0], z.iloc[:, 1]))


def auc_janelas(df, serie):
    m14 = df.index >= INI_TESTE
    m18 = df.index >= pd.Timestamp("2018-01-01")
    return {"serie_toda": auc(df["rec"], serie), "desde_2014-08": auc(df["rec"][m14], serie[m14]),
            "desde_2018-01": auc(df["rec"][m18], serie[m18])}


def corr_k(y, serie, ks=(-3, 0, 3, 6, 12)):
    out = {}
    for k in ks:
        z = pd.concat([serie, y.shift(-k)], axis=1).dropna()
        out["k=%d" % k] = round(float(z.iloc[:, 0].corr(z.iloc[:, 1])), 3) if len(z) > 12 else np.nan
    return out


def sens_fa(rec, s, lim):
    """Sensibilidade (% dos meses de recessao com escore >= limite) e alarme falso (% dos meses sem recessao com escore >= limite)."""
    alarme = s * 100 >= lim
    sens = float(alarme[rec == 1].mean() * 100) if (rec == 1).any() else np.nan
    fa = float(alarme[rec == 0].mean() * 100) if (rec == 0).any() else np.nan
    return sens, fa


def main():
    a.SERIES_ACESSORIO["Imovel"] = 21340
    bcb, _ = a.carrega_bcb(forcar=False)
    yahoo, _ = a.carrega_yahoo(forcar=False)
    d = a.prepara(bcb, yahoo, congelar=[a.COL_EMPRESTIMOS])
    y = le_recessao()
    h = historico(d)
    prob = d["prob"].rename("p")
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 40)

    # base de avaliacao: meses com rotulo de recessao
    df = h.join(prob, how="inner").join(y.rename("rec"), how="inner")
    p, ts = df["p"], df["ts"]
    w0, w1, w2 = PESOS_DOC
    cod = a.PESOS[0] * p + a.PESOS[1] * ts + a.PESOS[2] * df["as_orig"]

    print("TESTES DAS DECISOES - Risco Sistemico Brasil (versao 2)")
    print("Meses avaliados: %d (de %s a %s) | meses de recessao: %d | desde 2014-08: %d meses, %d de recessao" %
          (len(df), df.index.min().strftime("%Y-%m"), df.index.max().strftime("%Y-%m"), int(df["rec"].sum()),
           int((df.index >= INI_TESTE).sum()), int(df["rec"][df.index >= INI_TESTE].sum())))
    print("Conferencia do calculo original da Absorcao (deve ser ~0): diferenca maxima = %.2e" %
          float((h["ar_confere"] - h["ar_orig"]).abs().max()))

    # ------------------------------------------------------------------ TESTE 5
    print("\n" + "=" * 78)
    print("TESTE 5 - TAXA DE ABSORCAO")
    print("=" * 78)
    rk = h["rank_ev1"].value_counts(normalize=True).sort_index() * 100
    print("No calculo original, o autovalor usado (indice [1]) era, em cada mes, o de posicao...")
    print("   " + " | ".join("%dº maior: %.0f%%" % (k, v) for k, v in rk.items()))
    variantes = {
        "Absorcao ATUAL (autovalor [1], janela original)": df["as_orig"],
        "Maior autovalor, janela original (14 obs., 2 meses antes)": df["as_max_jan_orig"],
        "CORRIGIDA: maior autovalor, 15 obs. ate o mes": df["as_max_jan15"],
    }
    linhas = {}
    for nome, s in variantes.items():
        r = auc_janelas(df, s)
        r.update(corr_k(y, s))
        linhas[nome] = r
    t5 = pd.DataFrame(linhas).T
    print("\nAUC (0,5 = acaso; abaixo de 0,5 = sentido invertido) e correlacao com a recessao k meses depois:")
    print(t5.round(3).to_string())
    a14 = linhas["CORRIGIDA: maior autovalor, 15 obs. ate o mes"]["desde_2014-08"]
    atd = linhas["CORRIGIDA: maior autovalor, 15 obs. ate o mes"]["serie_toda"]
    ok_abs = bool(a14 > CRITERIO_AUC_ABS and atd > CRITERIO_AUC_ABS)
    print("\nCRITERIO (AUC > %.1f desde 2014-08 e na serie inteira): AUC desde 2014 = %.3f | serie inteira = %.3f" %
          (CRITERIO_AUC_ABS, a14, atd))
    print(">>> RESULTADO: a Absorcao %s." % ("PERMANECE no escore (com o calculo corrigido)" if ok_abs else "SAI do escore (vira indicador complementar)"))
    if a14 < 0.4 and atd < 0.4:
        print("    Atencao: AUC bem abaixo de 0,5 em ambas as janelas = a serie carrega informacao, mas com o SINAL INVERTIDO"
              " (cai em recessoes). Usa-la com peso positivo prejudica o escore. Inverter o sinal exigiria justificativa teorica.")

    # ------------------------------------------------------------------ TESTE 4
    print("\n" + "=" * 78)
    print("TESTE 4 - COMBINACOES SEM A REGRA DOS 45%")
    print("=" * 78)
    cands = {
        "A. So o modelo": p,
        "B. Modelo + Turbulencia": PESOS_MT[0] * p + PESOS_MT[1] * ts,
        "C. 3 componentes, pesos do doc. (Absorcao corrigida)": w0 * p + w1 * ts + w2 * df["as_max_jan15"],
        "C-ref. 3 componentes, pesos do doc. (Absorcao ATUAL)": w0 * p + w1 * ts + w2 * df["as_orig"],
        "Ref. Regra atual do codigo (45% + pesos do codigo)": pd.Series(np.where(p > a.LIMITE_PROB, p, cod), index=df.index).clip(upper=1),
    }
    print("Pesos: B = %.3f modelo + %.3f Turbulencia | C = %.3f / %.3f / %.3f (documento)" %
          (PESOS_MT[0], PESOS_MT[1], w0, w1, w2))
    linhas = {}
    for nome, s in cands.items():
        r = auc_janelas(df, s)
        r.update(corr_k(y, s))
        linhas[nome] = r
    t4 = pd.DataFrame(linhas).T
    print(t4.round(3).to_string())
    disputa = [k for k in cands if k[0] in ("A", "B", "C") and not k.startswith("C-ref")]
    v14 = t4.loc[disputa, "desde_2014-08"].astype(float)
    vtd = t4.loc[disputa, "serie_toda"].astype(float)
    w14, wtd = v14.idxmax(), vtd.idxmax()
    print("\nMaior AUC desde 2014-08: %s (%.3f)" % (w14, v14.max()))
    print("Maior AUC na serie inteira: %s (%.3f)" % (wtd, vtd.max()))
    if w14 == wtd:
        print(">>> RESULTADO: vale a combinacao '%s' (venceu nas duas janelas)." % w14)
        venc = w14
        if venc[0] in ("A", "B"):
            print("    Como (A) ou (B) venceu, a Absorcao sai do escore e passa a indicador complementar.")
    else:
        venc = None
        print(">>> RESULTADO: os dois criterios DIVERGEM. Nao ha vencedora pelo criterio combinado; decidir olhando as tabelas acima.")
    if ok_abs is False and venc and venc.startswith("C"):
        print("    Aviso: a combinacao C venceu, mas a Absorcao nao passou no Teste 5. Conferir antes de adotar.")

    # ------------------------------------------------------------------ TESTE 3
    print("\n" + "=" * 78)
    print("TESTE 3 - FAIXAS DO SEMAFORO (sensibilidade = recessoes captadas; alarme falso = meses sem recessao acima do limite)")
    print("=" * 78)
    m14 = df.index >= INI_TESTE
    sens14, fa14, resumo = {}, {}, {}
    for nome, s in cands.items():
        sens14[nome], fa14[nome] = {}, {}
        for lim in LIMITES:
            se, fa = sens_fa(df["rec"][m14], s[m14], lim)
            sens14[nome][">=%d%%" % lim] = round(se, 1)
            fa14[nome][">=%d%%" % lim] = round(fa, 1)
        resumo[nome] = {}
        for lim in (50, 65):
            se1, fa1 = sens_fa(df["rec"], s, lim)
            se2, fa2 = sens_fa(df["rec"][m14], s[m14], lim)
            resumo[nome]["%d%% serie toda" % lim] = "%.0f / %.0f" % (se1, fa1)
            resumo[nome]["%d%% desde 2014" % lim] = "%.0f / %.0f" % (se2, fa2)
    print("Sensibilidade (%) desde 2014-08, por limite:")
    print(pd.DataFrame(sens14).T.to_string())
    print("\nAlarme falso (%) desde 2014-08, por limite:")
    print(pd.DataFrame(fa14).T.to_string())
    print("\nNos limites propostos (formato 'sensibilidade / alarme falso', em %):")
    print(pd.DataFrame(resumo).T.to_string())

    # ------------------------------------------------------------------ Serie v2 recente
    idx = prob.index.union(h.index)
    pp = prob.reindex(idx)
    tt = h["ts"].reindex(idx)
    s_all = pd.DataFrame({
        "A_so_modelo": pp,
        "B_modelo_turb": PESOS_MT[0] * pp + PESOS_MT[1] * tt,
        "C_tres_corrigida": w0 * pp + w1 * tt + w2 * h["as_max_jan15"].reindex(idx),
        "C_ref_absorcao_atual": w0 * pp + w1 * tt + w2 * h["as_orig"].reindex(idx),
    })
    rec = s_all.loc[s_all["A_so_modelo"].notna()].loc["2025-03-01":] * 100
    print("\n" + "=" * 78)
    print("SERIE DA VERSAO 2 - ultimos meses (%) por combinacao (vazio = Turbulencia/Absorcao ainda nao calculaveis no mes)")
    print("=" * 78)
    t = rec.tail(14).round(1)
    t.index = t.index.strftime("%Y-%m")
    print(t.to_string())

    # ------------------------------------------------------------------ Excel
    a.SAIDA.mkdir(parents=True, exist_ok=True)
    arq = a.SAIDA / ("testes_decisoes-%s.xlsx" % datetime.now().strftime("%Y-%m-%d_%H%M"))
    serie_x = (s_all * 100).join(h[["turb", "ts", "ar_orig", "as_orig", "ar_max_jan15", "as_max_jan15"]], how="left")
    serie_x.index.name = "Data"
    with pd.ExcelWriter(arq) as w:
        serie_x.reset_index().assign(Data=lambda x: x["Data"].dt.date).to_excel(w, sheet_name="serie_v2", index=False)
        t5.round(4).reset_index().rename(columns={"index": "variante"}).to_excel(w, sheet_name="teste5_absorcao", index=False)
        t4.round(4).reset_index().rename(columns={"index": "combinacao"}).to_excel(w, sheet_name="teste4_combinacoes", index=False)
        pd.DataFrame(sens14).T.reset_index().rename(columns={"index": "combinacao"}).to_excel(w, sheet_name="teste3_sensibilidade", index=False)
        pd.DataFrame(fa14).T.reset_index().rename(columns={"index": "combinacao"}).to_excel(w, sheet_name="teste3_alarme_falso", index=False)
    print("\nArquivo gerado:", arq)
    print("Pronto. Copie TODO este texto e cole na conversa.")


if __name__ == "__main__":
    try:
        main()
    except RuntimeError as e:
        print("\nPAROU:", e)
        sys.exit(1)
