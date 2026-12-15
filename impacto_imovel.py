# -*- coding: utf-8 -*-
"""
impacto_imovel.py - Mede quanto um mes atipico da serie de imoveis (SGS 21340) muda o resultado.

Usa o atualiza_risco.py que ja esta na mesma pasta (src\\models). Nao baixa nada novo (usa as copias locais),
nao grava nada e nao altera nenhum arquivo.

Como rodar (da pasta raiz do projeto):
  .venv311\\Scripts\\python.exe src\\models\\impacto_imovel.py
  .venv311\\Scripts\\python.exe src\\models\\impacto_imovel.py 2026-10      (mes a suavizar; padrao 2026-10)

O que faz: troca o valor de 'Imovel' naquele mes pela media do mes anterior e do seguinte,
recalcula Turbulencia, Absorcao e a probabilidade final, e compara com o resultado atual.
"""
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import atualiza_risco as a  # noqa: E402


def calcula(d, mf, M):
    res, _ = a.acessorios_mes(mf, M)
    if res is None:
        return np.nan, np.nan, np.nan, np.nan
    p = float(d["prob"].loc[M])
    turb_s = float(d["st"].transform(pd.DataFrame({"Turbulência": [res[0]]}))[0, 0])
    ar_s = float(d["sa"].transform(pd.DataFrame({"AR": [res[1]]}))[0, 0])
    final, mod, _regra = a.combina(p, turb_s, ar_s)
    return mod * 100, final * 100, turb_s, ar_s


def main():
    mes = sys.argv[1] if len(sys.argv) > 1 else "2026-10"
    a.SERIES_ACESSORIO["Imovel"] = 21340
    bcb, _ = a.carrega_bcb(forcar=False)
    yahoo, _ = a.carrega_yahoo(forcar=False)
    d = a.prepara(bcb, yahoo, congelar=[a.COL_EMPRESTIMOS])

    mf0 = d["mf_full"]
    M0 = pd.Timestamp(mes + "-01")
    ant, dep = M0 - pd.DateOffset(months=1), M0 + pd.DateOffset(months=1)
    for m in (ant, M0, dep):
        if m not in mf0.index:
            print("PAROU: o mes %s nao esta nos dados de mercado." % m.strftime("%Y-%m"))
            return
    mf1 = mf0.copy()
    mf1.loc[M0, "Imovel"] = (mf0.loc[ant, "Imovel"] + mf0.loc[dep, "Imovel"]) / 2

    print("IMPACTO de suavizar o 'Imovel' (SGS 21340) em %s" % mes)
    print("Valor atual: %.3f | valor suavizado (media dos vizinhos): %.3f" % (mf0.loc[M0, "Imovel"], mf1.loc[M0, "Imovel"]))
    print("Abreviacoes: turb = Turbulencia escalada | pond = soma ponderada | FINAL = valor que a regra do codigo publica\n")

    linhas = []
    for M in [m for m in d["prob"].index if m >= ant - pd.DateOffset(months=3)]:
        a0 = calcula(d, mf0, M)
        a1 = calcula(d, mf1, M)
        linhas.append({
            "mes": M.strftime("%Y-%m"),
            "prob_modelo": round(float(d["prob"].loc[M]) * 100, 2),
            "turb_atual": round(a0[2], 3), "turb_suav": round(a1[2], 3),
            "pond_atual": round(a0[0], 2), "pond_suav": round(a1[0], 2),
            "FINAL_atual": round(a0[1], 2), "FINAL_suav": round(a1[1], 2),
        })
    tab = pd.DataFrame(linhas).set_index("mes")
    tab["dif_FINAL"] = (tab["FINAL_suav"] - tab["FINAL_atual"]).round(2)
    pd.set_option("display.width", 250)
    print(tab.to_string())
    print("\nPronto. Copie TODO este texto e cole na conversa.")


if __name__ == "__main__":
    main()
