# -*- coding: utf-8 -*-
"""
revisao_modelo.py - Diagnostico do modelo de Risco Sistemico (etapa de REVISAO).

So le as copias locais (atualizacao\\cache, data\\raw, atualizacao\\saida). Nao baixa nada,
nao grava nada, nao altera nenhum arquivo. Usa o atualiza_risco.py que esta na mesma pasta.

Como rodar (da pasta raiz do projeto):
  .venv311\\Scripts\\python.exe src\\models\\revisao_modelo.py

O que mede:
  [1] Acerto do modelo contra o rotulo de recessao (AUC) - em janelas diferentes
  [2] O que o modelo fez em cada recessao (antes, durante, quando passou de 45%)
  [3] Acertos e alarmes falsos em limites de 30%, 45% e 60%
  [4] Se a probabilidade ANTECIPA ou apenas ACOMPANHA a recessao (correlacao com defasagens)
  [5] Concentracao de importancia das variaveis
  [6] Efeito de usar os pesos do DOCUMENTO no lugar dos pesos do CODIGO (exploratorio)

ATENCAO: nao sei em que periodo o rf_retreino_dez24.pkl foi treinado. Se ele viu dados de 2014 em diante,
os numeros de [1] a [4] sao OTIMISTAS (dentro da amostra). Leia como diagnostico, nao como prova de desempenho.
"""
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import atualiza_risco as a  # noqa: E402

PESOS_DOC = (0.393, 0.425, 0.182)   # modelo, turbulencia, absorcao (conforme o documento do plano de reativacao)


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


def auc(y, p):
    from sklearn.metrics import roc_auc_score
    if y.nunique() < 2 or len(y) < 12:
        return None
    return float(roc_auc_score(y, p))


def le_recessao():
    r = pd.read_excel(a.RAW / "recessao_br.xlsx")
    col = [c for c in r.columns if c != "Data"][0]
    r["Data"] = pd.to_datetime(r["Data"])
    y = r.set_index("Data")[col].sort_index()
    return y[~y.index.duplicated(keep="last")].astype(int)


def ultimo_componentes():
    arqs = sorted(a.SAIDA.glob("risco_sistemico_recalculado-*.xlsx"), key=lambda p: p.stat().st_mtime)
    if not arqs:
        return None, None
    c = pd.read_excel(arqs[-1], sheet_name="componentes")
    c["Data"] = pd.to_datetime(c["Data"])
    return c, arqs[-1].name


def main():
    a.SERIES_ACESSORIO["Imovel"] = 21340
    bcb, _ = a.carrega_bcb(forcar=False)
    yahoo, _ = a.carrega_yahoo(forcar=False)
    d = a.prepara(bcb, yahoo, congelar=[a.COL_EMPRESTIMOS])
    prob, rf, nomes = d["prob"], d["rf"], d["nomes"]
    y = le_recessao()
    comum = prob.index.intersection(y.index)
    p, yy = prob.loc[comum], y.loc[comum]
    print("REVISAO DO MODELO - Risco Sistemico (Random Forest, so aplicacao)")
    print("Meses com modelo e rotulo de recessao em comum: %d (de %s a %s) | meses de recessao no rotulo: %d" %
          (len(comum), comum.min().strftime("%Y-%m"), comum.max().strftime("%Y-%m"), int(yy.sum())))

    print("\n[1] AUC (1,0 = perfeito; 0,5 = igual a sorteio) - lembrar: pode ser dentro da amostra")
    for nome, ini in [("toda a serie", "2000-01-01"), ("desde 2014-08 (janela de teste do codigo)", "2014-08-01"),
                      ("desde 2018-01", "2018-01-01")]:
        m = comum[comum >= pd.Timestamp(ini)]
        v = auc(yy.loc[m], p.loc[m])
        print("  %-45s meses %3d | meses de recessao %3d | AUC %s" %
              (nome, len(m), int(yy.loc[m].sum()), "n/d" if v is None else "%.3f" % v))

    print("\n[2] Cada recessao do rotulo")
    bl = blocos(yy)
    linhas = []
    for ini, fim in bl:
        ant = p.loc[ini - pd.DateOffset(months=12): ini - pd.DateOffset(months=1)]
        dur = p.loc[ini:fim]
        janela = p.loc[ini - pd.DateOffset(months=12): fim]
        acima = janela[janela > a.LIMITE_PROB]
        quando = None if acima.empty else int(round((acima.index[0] - ini).days / 30.4))
        linhas.append({"inicio": ini.strftime("%Y-%m"), "fim": fim.strftime("%Y-%m"), "meses": len(dur),
                       "prob_media_12m_antes": None if ant.empty else round(ant.mean() * 100, 1),
                       "prob_media_durante": round(dur.mean() * 100, 1), "pico": round(dur.max() * 100, 1),
                       "1o_mes_>45%_vs_inicio": quando})
    pd.set_option("display.width", 250)
    print(pd.DataFrame(linhas).to_string(index=False) if linhas else "  nenhuma recessao no rotulo")
    print("  (ultima coluna: meses entre o inicio da recessao e o 1o mes acima de 45% na janela de 12 meses antes ate o fim;"
          " negativo = antecipou; positivo = atrasou; vazio = nunca passou)")

    print("\n[3] Acertos e alarmes falsos desde 2014-08")
    m = comum[comum >= pd.Timestamp("2014-08-01")]
    pm, ym = p.loc[m], yy.loc[m]
    tab = []
    for lim in (0.30, 0.45, 0.60):
        alarme = pm > lim
        tab.append({"limite": "%d%%" % round(lim * 100),
                    "acerta_em_recessao_%": round(float(alarme[ym == 1].mean() * 100), 1) if (ym == 1).any() else None,
                    "alarme_falso_fora_%": round(float(alarme[ym == 0].mean() * 100), 1) if (ym == 0).any() else None})
    print(pd.DataFrame(tab).to_string(index=False))

    print("\n[4] A probabilidade antecipa ou acompanha? (correlacao da prob. de hoje com a recessao k meses a frente)")
    lin = []
    for k in (-6, -3, 0, 3, 6, 12):
        z = pd.concat([p, yy.shift(-k)], axis=1).dropna()
        lin.append({"k_meses": k, "correlacao": round(float(z.iloc[:, 0].corr(z.iloc[:, 1])), 3) if len(z) > 12 else None})
    print(pd.DataFrame(lin).to_string(index=False))
    print("  k > 0: a prob. de hoje se relaciona com a recessao de k meses DEPOIS (antecipa). k < 0: so reage ao que ja aconteceu.")
    print("  Se a maior correlacao esta em k = 0 ou k < 0, o modelo e coincidente/defasado.")

    print("\n[5] Importancia das variaveis no Random Forest")
    imp = pd.Series(rf.feature_importances_, index=nomes).sort_values(ascending=False)
    print("  Top 3 somam %.1f%% | Top 10 somam %.1f%% | variaveis com peso < 0,5%%: %d de %d" %
          (imp.iloc[:3].sum() * 100, imp.iloc[:10].sum() * 100, int((imp < 0.005).sum()), len(imp)))
    print(imp.head(10).mul(100).round(2).rename("peso_%").to_string())

    print("\n[6] Pesos do CODIGO x pesos do DOCUMENTO (exploratorio: aplico os pesos do documento aos mesmos componentes)")
    c, nome_arq = ultimo_componentes()
    if c is None:
        print("  Nao achei o Excel de atualizacao\\saida. Rode antes o atualiza_risco.py (comando rodar).")
    else:
        c = c.dropna(subset=["turbulencia_scalada", "absorcao_scalada"]).copy()
        pr = c["prob_modelo_pct"] / 100
        c["pond_codigo"] = c["ponderada_pct"]
        c["pond_doc"] = (PESOS_DOC[0] * pr + PESOS_DOC[1] * c["turbulencia_scalada"] + PESOS_DOC[2] * c["absorcao_scalada"]) * 100
        c["final_codigo"] = c["Probabilidade_recalculada"]
        c["final_doc"] = pd.Series(np.where(pr > a.LIMITE_PROB, pr * 100, c["pond_doc"]), index=c.index).clip(upper=100)
        c["dif_final"] = c["final_doc"] - c["final_codigo"]
        t = c[["Data", "prob_modelo_pct", "pond_codigo", "pond_doc", "final_codigo", "final_doc", "dif_final"]].tail(14).round(1)
        t["Data"] = t["Data"].dt.strftime("%Y-%m")
        print("  Fonte:", nome_arq)
        print(t.to_string(index=False))
        print("  Diferenca media (doc - codigo) no valor FINAL: %.1f p.p. | maior diferenca absoluta: %.1f p.p." %
              (c["dif_final"].mean(), c["dif_final"].abs().max()))
        print("  Meses em que a soma ponderada do codigo passa de 100%% (teto): %d de %d" % (int((c['pond_codigo'] > 100).sum()), len(c)))

    print("\nPronto. Copie TODO este texto e cole na conversa.")


if __name__ == "__main__":
    try:
        main()
    except RuntimeError as e:
        print("\nPAROU:", e)
        sys.exit(1)
