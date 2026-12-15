# -*- coding: utf-8 -*-
"""
avalia_componentes.py - Avalia cada componente do indicador contra o rotulo de recessao.

Pergunta que responde: a Turbulencia e a Absorcao ajudam a detectar (ou antecipar) recessoes?
E a regra atual (45% + soma ponderada) e melhor do que usar so o modelo ou outra combinacao?

Usa o atualiza_risco.py que esta na mesma pasta e so as copias locais (atualizacao\\cache, data\\raw).
Nao baixa nada. Grava apenas um Excel novo em atualizacao\\saida (historico dos componentes, com hora no nome).

Como rodar (da pasta raiz do projeto):
  .venv311\\Scripts\\python.exe src\\models\\avalia_componentes.py

CUIDADOS:
- Usa a serie de imoveis SGS 21340 (mensal) em todo o historico. O codigo original usava a 28443 (trimestral)
  para os meses antigos, entao os valores historicos de Turbulencia/Absorcao podem diferir dos publicados.
- Turbulencia e Absorcao sao calculadas "como se fosse hoje" em cada mes (so com dados ate aquele mes).
- Turbulencia e Absorcao nao foram treinadas com o rotulo (so os pesos foram calibrados em 3 datas),
  entao a avaliacao delas e mais justa do que a do Random Forest. Mesmo assim sao poucas recessoes.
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

PESOS_DOC = (0.393, 0.425, 0.182)   # modelo, turbulencia, absorcao (documento do plano de reativacao)


def le_recessao():
    r = pd.read_excel(a.RAW / "recessao_br.xlsx")
    col = [c for c in r.columns if c != "Data"][0]
    r["Data"] = pd.to_datetime(r["Data"])
    y = r.set_index("Data")[col].sort_index()
    return y[~y.index.duplicated(keep="last")].astype(int)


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


def historico_componentes(d, fim):
    linhas = []
    for M in d["mf_full"].index:
        if M > fim:
            break
        res, _ = a.acessorios_mes(d["mf_full"], M)
        if res is None:
            continue
        turb, ar = res
        ts = float(d["st"].transform(pd.DataFrame({"Turbulência": [turb]}))[0, 0])
        as_ = float(d["sa"].transform(pd.DataFrame({"AR": [ar]}))[0, 0])
        linhas.append({"Data": M, "turb": turb, "ar": ar, "ts": ts, "as": as_})
    if not linhas:
        raise RuntimeError("Nao consegui calcular Turbulencia/Absorcao para nenhum mes do historico.")
    return pd.DataFrame(linhas).set_index("Data")


def auc(y, s):
    from sklearn.metrics import roc_auc_score
    z = pd.concat([y, s], axis=1).dropna()
    if z.iloc[:, 0].nunique() < 2 or len(z) < 12:
        return None
    return float(roc_auc_score(z.iloc[:, 0], z.iloc[:, 1]))


def main():
    a.SERIES_ACESSORIO["Imovel"] = 21340
    bcb, _ = a.carrega_bcb(forcar=False)
    yahoo, _ = a.carrega_yahoo(forcar=False)
    d = a.prepara(bcb, yahoo, congelar=[a.COL_EMPRESTIMOS])
    y = le_recessao()
    h = historico_componentes(d, y.index.max())
    df = h.join(d["prob"].rename("prob"), how="inner").join(y.rename("rec"), how="inner")
    p, ts, as_ = df["prob"], df["ts"], df["as"]
    cod = a.PESOS[0] * p + a.PESOS[1] * ts + a.PESOS[2] * as_
    doc = PESOS_DOC[0] * p + PESOS_DOC[1] * ts + PESOS_DOC[2] * as_
    S = {
        "Modelo (Random Forest)": p,
        "Turbulencia": ts,
        "Absorcao": as_,
        "Ponderada, pesos do codigo (sem regra de 45%)": cod,
        "Ponderada, pesos do documento (sem regra de 45%)": doc,
        "Media simples dos 3 componentes": (p + ts + as_) / 3,
        "Regra do codigo (45% + ponderada)": pd.Series(np.where(p > a.LIMITE_PROB, p, cod), index=df.index).clip(upper=1),
    }
    print("AVALIACAO DOS COMPONENTES contra o rotulo de recessao")
    print("Meses avaliados: %d (de %s a %s) | meses de recessao: %d" %
          (len(df), df.index.min().strftime("%Y-%m"), df.index.max().strftime("%Y-%m"), int(df["rec"].sum())))
    print("Soma dos pesos: codigo = %.3f | documento = %.3f" % (float(np.sum(a.PESOS)), float(np.sum(PESOS_DOC))))

    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)

    print("\n[1] AUC por janela (0,5 = sorteio; 1,0 = perfeito)")
    janelas = [("toda a serie", "2000-01-01"), ("desde 2014-08", "2014-08-01"), ("desde 2018-01", "2018-01-01")]
    tab = {}
    for nome, serie in S.items():
        linha = {}
        for jn, ini in janelas:
            m = df.index >= pd.Timestamp(ini)
            v = auc(df["rec"][m], serie[m])
            linha[jn] = None if v is None else round(v, 3)
        tab[nome] = linha
    print(pd.DataFrame(tab).T.to_string())
    for jn, ini in janelas:
        m = df.index >= pd.Timestamp(ini)
        print("   janela '%s': %d meses, %d de recessao" % (jn, int(m.sum()), int(df["rec"][m].sum())))

    print("\n[2] Antecipa ou acompanha? Correlacao do valor de hoje com a recessao k meses a frente")
    lin = {}
    for nome, serie in S.items():
        linha = {}
        for k in (-6, -3, 0, 3, 6, 12):
            z = pd.concat([serie, y.shift(-k)], axis=1).dropna()
            linha["k=%d" % k] = round(float(z.iloc[:, 0].corr(z.iloc[:, 1])), 3) if len(z) > 12 else None
        lin[nome] = linha
    t2 = pd.DataFrame(lin).T
    t2["melhor_k"] = t2.idxmax(axis=1)
    print(t2.to_string())
    print("   Maior correlacao em k > 0: a serie antecipa. Em k = 0: acompanha. Em k < 0: so reage.")

    print("\n[3] Valor padronizado (z) nos 6 meses ANTES e DURANTE cada recessao (z alto antes = sinal antecipado)")
    zs = (pd.DataFrame(S) - pd.DataFrame(S).mean()) / pd.DataFrame(S).std()
    cols = {}
    for ini, fim in blocos(y.loc[df.index.min(): df.index.max()]):
        if ini - pd.DateOffset(months=6) < df.index.min():
            continue
        antes = zs.loc[ini - pd.DateOffset(months=6): ini - pd.DateOffset(months=1)].mean()
        dur = zs.loc[ini:fim].mean()
        cols["%s antes" % ini.strftime("%Y-%m")] = antes
        cols["%s durante" % ini.strftime("%Y-%m")] = dur
    if cols:
        print(pd.DataFrame(cols).round(2).to_string())
    else:
        print("   nenhuma recessao com 6 meses de historico antes.")

    SAIDA = a.SAIDA
    SAIDA.mkdir(parents=True, exist_ok=True)
    saida = pd.DataFrame({"prob_modelo": p, "turbulencia": df["turb"], "absorcao": df["ar"], "turbulencia_escalada": ts,
                          "absorcao_escalada": as_, "ponderada_codigo": cod, "ponderada_documento": doc,
                          "recessao_rotulo": df["rec"]})
    saida.index.name = "Data"
    arq = SAIDA / ("componentes_historicos-%s.xlsx" % datetime.now().strftime("%Y-%m-%d_%H%M"))
    saida.reset_index().assign(Data=lambda x: x["Data"].dt.date).to_excel(arq, index=False)
    print("\nArquivo gerado:", arq)
    print("Pronto. Copie TODO este texto e cole na conversa.")


if __name__ == "__main__":
    try:
        main()
    except RuntimeError as e:
        print("\nPAROU:", e)
        sys.exit(1)
