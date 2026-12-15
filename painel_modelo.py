# -*- coding: utf-8 -*-
"""
painel_modelo.py - Passo 3 do painel de paises: modelo de INICIO de recessao (3, 6, 9 e 12 meses, mais o de 1 mes)
treinado com dezenas de paises e testado com varios cortes, para dizer com dados quais horizontes sustentam uma previsao.

DESENHO (combinado com voce)
  Quem entra   paises com acoes e juros de 10 anos disponiveis desde 2005 (criterio de DADOS, nao de resultado).
  Rotulo       recessao tecnica (2+ trimestres de PIB negativo; episodios separados por ate 2 trimestres positivos sao
               FUNDIDOS) com QUEDA ACUMULADA MINIMA (padrao 1,0%), para tirar oscilacoes pequenas.
  Alvo         "uma recessao COMECA nos proximos H meses", avaliado so nos meses FORA de recessao (antecipacao, nao persistencia).
  Pesos        cada pais conta igual (nao cada episodio): paises muito volateis nao dominam o treino.
  Modelos      A = mercado (acoes e juros de 10 anos; todos os paises, inclui o Brasil)
               A+curva = A mais a inclinacao da curva (juro 10 anos - 3 meses); so paises que tem a taxa de 3 meses (Brasil nao tem)
               B = A mais o CLI da OCDE (so ~17 paises; o CLI e revisado depois de publicado: otimista em teste historico)
  Validacao    (1) deixando cada PAIS de fora; (2) deixando cada CRISE GLOBAL de fora (2007-09 e 2019-21);
               (3) em TEMPO REAL: reestima ano a ano so com o passado (desde 2005);
               (4) robustez: sem os 5 paises mais volateis.
  Calibracao   as probabilidades sao calibradas (Platt) com os paises emergentes, fora da amostra.

Comandos (da pasta raiz do projeto, ambiente .venv311):
  .venv311\\Scripts\\python.exe src\\models\\painel_modelo.py rotulo       (como o rotulo se comporta; escolhe a queda minima)
  .venv311\\Scripts\\python.exe src\\models\\painel_modelo.py rodar        (validacao completa e curva do Brasil)
  opcoes do rodar: --queda-min 1.0  --fusao 2  --lag-cli 2  --bootstrap 30  --modelo A

Precisa de painel_pib.pkl (painel_paises.py baixar) e painel_vars.pkl (painel_dados.py baixar) em atualizacao\\cache.
Grava so em atualizacao\\saida\\.

LIMITES: PIB trimestral so da o mes de inicio ao trimestre; as recessoes de varios paises no mesmo ano (crises globais) nao sao
independentes; o Brasil tem poucos episodios, entao a nota dele e menos precisa que a do grupo de emergentes.
"""
import argparse
import logging
import pickle
import sys
import warnings
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
sys.path.insert(0, str(Path(__file__).resolve().parent))
import atualiza_risco as a  # noqa: E402

CACHE_PIB = a.CACHE / "painel_pib.pkl"
CACHE_VARS = a.CACHE / "painel_vars.pkl"
HORIZ = (1, 3, 6, 9, 12)
INICIO_PIB = pd.Period("1995Q1", freq="Q")
INICIO_MES = pd.Timestamp("1996-01-01")
AGREG = {"OECD", "OECDE", "G20", "G7", "EA", "EA19", "EA20", "EA21", "EU", "EU27", "EU27_2020", "EU28", "USMCA", "NAFTA", "OECDAM",
         "OECDSO", "OECDAO", "WLD", "A5M", "NMEC", "OECD_NMEC", "BRIICS"}
EMERGENTES = ["BRA", "MEX", "CHL", "COL", "ZAF", "POL", "HUN", "CZE", "RUS", "KOR"]
GLOBAIS = [(pd.Timestamp("2007-01-01"), pd.Timestamp("2009-12-01")), (pd.Timestamp("2019-01-01"), pd.Timestamp("2021-06-01"))]
FEATS_A = ["ret6", "ret12", "dd12", "dy6", "dy12"]
FEATS = {"A": FEATS_A, "A+curva": FEATS_A + ["slope"], "B": FEATS_A + ["cli", "dcli6"]}
CODACE_BRA = [("2008Q4", "2009Q1"), ("2014Q2", "2016Q4"), ("2020Q1", "2020Q2")]
NAVY, TEAL, GRAY, RED = "#021832", "#2E9C8A", "#A6A6A6", "#EE3550"


# ============================================================================
# DADOS
# ============================================================================
def carrega():
    for arq, msg in ((CACHE_PIB, "painel_paises.py baixar"), (CACHE_VARS, "painel_dados.py baixar")):
        if not arq.exists():
            raise RuntimeError("Nao achei %s. Rode antes: %s" % (arq.name, msg))
    with open(CACHE_PIB, "rb") as f:
        pib = pickle.load(f)
    with open(CACHE_VARS, "rb") as f:
        vars_ = pickle.load(f)
    return {p: s for p, s in pib["pib"].items() if p not in AGREG}, pib.get("nome", {}), vars_


def episodios(g, queda_min=1.0, fusao=2, inicio=INICIO_PIB):
    """Recessao tecnica com fusao e queda acumulada minima. Devolve lista de (primeiro, ultimo, queda_%) em trimestres."""
    s = g[g.index >= inicio].sort_index()
    runs, ini, prev = [], None, None
    for q, v in s.items():
        cont = prev is not None and (q - prev).n == 1
        if v < 0:
            if ini is None or not cont:
                if ini is not None and (prev - ini).n >= 1:
                    runs.append([ini, prev])
                ini = q
            prev = q
        else:
            if ini is not None and (prev - ini).n >= 1:
                runs.append([ini, prev])
            ini, prev = None, q
    if ini is not None and (prev - ini).n >= 1:
        runs.append([ini, prev])
    fund = []
    for r in runs:
        if fund and (r[0] - fund[-1][1]).n - 1 <= fusao:
            fund[-1][1] = r[1]
        else:
            fund.append(r)
    out = []
    for i0, i1 in fund:
        seg = s[(s.index >= i0) & (s.index <= i1)]
        queda = -(np.prod(1 + seg.values / 100.0) - 1) * 100
        if queda >= queda_min:
            out.append((i0, i1, float(queda)))
    return out


def monta_painel(pib, vars_, queda_min, fusao, lag_cli, desde_mercado="2005-01-01"):
    lim = pd.Timestamp(desde_mercado)
    elegiveis, excl = [], []
    for p in sorted(pib):
        S, Y = vars_.get((p, "SHARE")), vars_.get((p, "IRLT"))
        if S is not None and Y is not None and len(S) and len(Y) and S.index.min() <= lim and Y.index.min() <= lim:
            elegiveis.append(p)
        else:
            excl.append(p)
    ult_mes = max(vars_[(p, "SHARE")].index.max() for p in elegiveis)
    idx = pd.date_range(INICIO_MES, ult_mes, freq="MS")
    quadros, info = [], {}
    for p in elegiveis:
        S = vars_[(p, "SHARE")].reindex(idx)
        Y = vars_[(p, "IRLT")].reindex(idx)
        Y3 = vars_.get((p, "IR3TIB"))
        C = vars_.get((p, "CLI"))
        f = pd.DataFrame(index=idx)
        f["ret6"] = np.log(S / S.shift(6))
        f["ret12"] = np.log(S / S.shift(12))
        f["dd12"] = S / S.rolling(12, min_periods=12).max() - 1
        f["dy6"] = Y - Y.shift(6)
        f["dy12"] = Y - Y.shift(12)
        f["slope"] = (Y - Y3.reindex(idx)) if Y3 is not None and len(Y3) else np.nan
        if C is not None and len(C):
            C = C.reindex(idx).shift(lag_cli)
            f["cli"], f["dcli6"] = C - 100, C - C.shift(6)
        else:
            f["cli"], f["dcli6"] = np.nan, np.nan
        eps = episodios(pib[p], queda_min, fusao)
        ult_q = pib[p].index.max()
        corte = (ult_q.start_time.to_period("M") - 1).to_timestamp()      # inicio de episodio so e confirmado ate o trimestre anterior ao ultimo
        inicios = [e[0].start_time.to_period("M").to_timestamp() for e in eps]
        fins = [e[1].end_time.to_period("M").to_timestamp() for e in eps]
        rec = pd.Series(False, index=idx)
        for i0, i1 in zip(inicios, fins):
            rec[(idx >= i0) & (idx <= i1)] = True
        pos = np.array([idx.get_indexer([i])[0] if i in idx else -1 for i in inicios])
        for H in HORIZ:
            y = np.zeros(len(idx))
            for k in range(len(idx)):
                if any(k < s <= k + H for s in pos if s >= 0):
                    y[k] = 1.0
            y = pd.Series(y, index=idx)
            y[idx + pd.DateOffset(months=H) > corte] = np.nan           # alvo ainda nao confirmado
            y[rec] = np.nan                                              # so meses fora de recessao
            f["y%d" % H] = y
        f["rec"] = rec
        f["pais"], f["data"] = p, idx
        f["em"] = p in EMERGENTES
        quadros.append(f.reset_index(drop=True))
        info[p] = {"episodios": eps, "volat": float(pib[p][pib[p].index >= INICIO_PIB].std())}
    return pd.concat(quadros, ignore_index=True), info, elegiveis, excl


# ============================================================================
# MODELO
# ============================================================================
def pesos(paises):
    cont = paises.map(paises.value_counts()).values.astype(float)
    w = 1.0 / cont
    return w * len(w) / w.sum()


def ajusta(D, cols, y, C=0.3):
    from sklearn.linear_model import LogisticRegression
    X = D[cols].values.astype(float)
    mu, sd = X.mean(0), X.std(0)
    sd[sd == 0] = 1
    m = LogisticRegression(C=C, max_iter=3000)
    m.fit(np.clip((X - mu) / sd, -5, 5), D[y].values.astype(int), sample_weight=pesos(D["pais"]))
    return mu, sd, m


def prever(mod, D, cols):
    mu, sd, m = mod
    return m.predict_proba(np.clip((D[cols].values.astype(float) - mu) / sd, -5, 5))[:, 1]


def _tem_duas_classes(D, y):
    return D[y].nunique() == 2 and D[y].sum() >= 3


def loco(P, cols, y, paises=None):
    D = P.dropna(subset=cols + [y])
    if paises is not None:
        D = D[D["pais"].isin(paises)]
    out = []
    for p in D["pais"].unique():
        tr, te = D[D["pais"] != p], D[D["pais"] == p]
        if not _tem_duas_classes(tr, y):
            continue
        out.append(te[["pais", "data", "em"]].assign(y=te[y].values, p=prever(ajusta(tr, cols, y), te, cols)))
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame(columns=["pais", "data", "em", "y", "p"])


def tempo_real(P, cols, y, H, ano0=2005):
    D = P.dropna(subset=cols + [y])
    out = []
    for ano in range(ano0, int(D["data"].dt.year.max()) + 1):
        te = D[D["data"].dt.year == ano]
        tr = D[D["data"] <= pd.Timestamp(ano, 1, 1) - pd.DateOffset(months=H + 1)]
        if len(te) == 0 or not _tem_duas_classes(tr, y):
            continue
        out.append(te[["pais", "data", "em"]].assign(y=te[y].values, p=prever(ajusta(tr, cols, y), te, cols)))
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame(columns=["pais", "data", "em", "y", "p"])


def cortes_crise(P, cols, y, H):
    D = P.dropna(subset=cols + [y])
    out = []
    for k, (a0, b0) in enumerate(GLOBAIS):
        te = D[(D["data"] >= a0) & (D["data"] <= b0)]
        tr = D[(D["data"] < a0 - pd.DateOffset(months=H)) | (D["data"] > b0 + pd.DateOffset(months=6))]
        if len(te) == 0 or not _tem_duas_classes(tr, y):
            continue
        out.append(te[["pais", "data", "em"]].assign(y=te[y].values, p=prever(ajusta(tr, cols, y), te, cols), corte="%d-%d" % (a0.year, b0.year)))
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame(columns=["pais", "data", "em", "y", "p", "corte"])


def auc(y, p):
    from sklearn.metrics import roc_auc_score
    y = np.asarray(y)
    if len(y) < 12 or len(np.unique(y)) < 2:
        return np.nan
    return float(roc_auc_score(y, p))


def metricas(df):
    if df is None or len(df) == 0:
        return {"n": 0, "pos": 0, "AUC_conjunto": np.nan, "AUC_medio_pais": np.nan, "AUC_medio_emergentes": np.nan, "AUC_BRA": np.nan, "pos_BRA": 0}
    por_pais, por_em = [], []
    for p, g in df.groupby("pais"):
        if g["y"].sum() >= 1 and (g["y"] == 0).sum() >= 24:
            v = auc(g["y"], g["p"])
            if not np.isnan(v):
                por_pais.append(v)
                if g["em"].iloc[0]:
                    por_em.append(v)
    b = df[df["pais"] == "BRA"]
    return {"n": len(df), "pos": int(df["y"].sum()), "AUC_conjunto": auc(df["y"], df["p"]),
            "AUC_medio_pais": float(np.mean(por_pais)) if por_pais else np.nan,
            "AUC_medio_emergentes": float(np.mean(por_em)) if por_em else np.nan,
            "AUC_BRA": auc(b["y"], b["p"]) if len(b) else np.nan, "pos_BRA": int(b["y"].sum()) if len(b) else 0}


def fora_globais(df):
    m = pd.Series(True, index=df.index)
    for a0, b0 in GLOBAIS:
        m &= ~((df["data"] >= a0) & (df["data"] <= b0))
    return df[m]


def platt(p, y):
    from sklearn.linear_model import LogisticRegression
    z = np.log(np.clip(p, 1e-4, 1 - 1e-4) / (1 - np.clip(p, 1e-4, 1 - 1e-4))).reshape(-1, 1)
    m = LogisticRegression(C=1e4, max_iter=2000).fit(z, y.astype(int))
    return float(m.coef_[0][0]), float(m.intercept_[0])


def aplica_platt(p, par):
    z = np.log(np.clip(p, 1e-4, 1 - 1e-4) / (1 - np.clip(p, 1e-4, 1 - 1e-4)))
    return 1 / (1 + np.exp(-(par[0] * z + par[1])))


# ============================================================================
# COMANDO ROTULO
# ============================================================================
def cmd_rotulo(args):
    pib, nome, vars_ = carrega()
    pd.set_option("display.width", 250)
    pd.set_option("display.max_rows", 200)
    P, info, elegiveis, excl = monta_painel(pib, vars_, args.queda_min, args.fusao, args.lag_cli)
    print("ROTULO DE RECESSAO DO PAINEL (recessao tecnica, 2+ trimestres de PIB negativo)")
    print("Paises no painel (acoes e juros de 10 anos desde 2005): %d | fora: %s" % (len(elegiveis), ", ".join(excl)))
    print("Fusao: episodios separados por ate %d trimestre(s) positivo(s) viram um so." % args.fusao)
    print("\n[1] SENSIBILIDADE A QUEDA ACUMULADA MINIMA (so paises do painel)")
    lin = []
    for q in (0.0, 0.5, 1.0, 1.5, 2.0, 3.0):
        todos, bra = [], []
        for p in elegiveis:
            eps = episodios(pib[p], q, args.fusao)
            todos += [(p, e[0]) for e in eps]
            if p == "BRA":
                bra = eps
        glob = sum(1 for _, i0 in todos if i0.year in (2008, 2009, 2020))
        anos = len({i0.year for _, i0 in todos})
        por_pais = pd.Series([p for p, _ in todos]).value_counts() if todos else pd.Series(dtype=int)
        lin.append({"queda_min_%": q, "episodios": len(todos), "paises_com_episodio": len(por_pais), "max_por_pais": int(por_pais.max()) if len(por_pais) else 0,
                    "em_2008-09_ou_2020": glob, "anos_distintos": anos, "episodios_BRA": len(bra)})
    print(pd.DataFrame(lin).to_string(index=False))
    print("\n[2] BRASIL com queda minima de %.1f%% e fusao de %d trimestre(s)" % (args.queda_min, args.fusao))
    eb = episodios(pib["BRA"], args.queda_min, args.fusao) if "BRA" in pib else []
    for i0, i1, q in eb:
        print("   %s a %s | queda acumulada %.1f%%" % (i0, i1, q))
    print("   Datacao oficial (CODACE): " + "; ".join("%s a %s" % x for x in CODACE_BRA))
    achou = ["%s a %s" % (a_, b_) for a_, b_ in CODACE_BRA if any(str(e[0]) <= b_ and str(e[1]) >= a_ for e in eb)]
    print("   Oficiais cobertos pelo rotulo: %d de %d | episodios do rotulo sem recessao oficial: %s" % (
        len(achou), len(CODACE_BRA), "; ".join("%s a %s" % (e[0], e[1]) for e in eb if not any(e[0] <= pd.Period(b_, freq="Q") and e[1] >= pd.Period(a_, freq="Q") for a_, b_ in CODACE_BRA)) or "nenhum"))
    print("\n[3] PAISES MAIS VOLATEIS (desvio-padrao do crescimento trimestral do PIB desde 1995) - sairao no teste de robustez")
    vol = pd.Series({p: info[p]["volat"] for p in elegiveis}).sort_values(ascending=False)
    print(vol.round(2).head(10).to_string())
    print("\n[4] EPISODIOS POR PAIS com a queda minima atual")
    pp = pd.Series({p: len(info[p]["episodios"]) for p in elegiveis}).sort_values(ascending=False)
    print(", ".join("%s %d" % (p, n) for p, n in pp.items()))
    print("\nLEITURA: escolho a queda minima que (i) mantem as recessoes oficiais do Brasil e (ii) tira episodios de oscilacao pequena. "
          "Se a linha de 1,0% ja fizer isso, ela fica como padrao.")
    print("Pronto. Copie TODO este texto e cole na conversa.")


# ============================================================================
# COMANDO RODAR
# ============================================================================
def figura(curva, caminho, titulo):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.style.use("default")
    plt.rcParams.update({"font.family": ["Arial", "Liberation Sans", "DejaVu Sans"], "font.size": 11, "text.color": "#595959",
                         "xtick.color": "#595959", "ytick.color": "#595959"})
    fig, ax = plt.subplots(figsize=(10.5, 4.8))
    x = np.arange(len(curva))
    v = curva["prob_calibrada"].values * 100
    lo, hi = curva["p10"].values * 100, curva["p90"].values * 100
    ax.bar(x, v, 0.55, color=NAVY, edgecolor="none", label="Probabilidade estimada (Brasil)")
    ax.errorbar(x, v, yerr=[np.clip(v - lo, 0, None), np.clip(hi - v, 0, None)], fmt="none", ecolor=RED, elinewidth=2, capsize=6, label="Intervalo (10% a 90%)")
    ax.scatter(x, curva["taxa_base_emergentes"].values * 100, marker="D", s=55, color="white", edgecolor=GRAY, linewidths=2, zorder=5, label="Taxa-base (emergentes)")
    for i, t in enumerate(v):
        ax.text(x[i], max(hi[i], t) + 0.8, "%.0f%%" % t, ha="center", fontsize=10, color="#404040")
    ax.set_xticks(x)
    ax.set_xticklabels(["%d %s" % (h, "mês" if h == 1 else "meses") for h in curva["horizonte"]])
    ax.set_ylim(0, max(25, float(np.nanmax(hi)) * 1.3))
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda t, _: "%d%%" % t))
    for s in ax.spines.values():
        s.set_visible(False)
    ax.grid(axis="y", color="#D9D9D9")
    ax.set_axisbelow(True)
    ax.tick_params(length=0)
    ax.set_title(titulo, fontsize=15, color="#595959", pad=14)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.08), ncol=3, frameon=False, fontsize=10)
    fig.tight_layout()
    fig.savefig(caminho, dpi=200)
    plt.close(fig)


def cmd_rodar(args):
    pib, nome, vars_ = carrega()
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 40)
    pd.set_option("display.max_rows", 200)
    P, info, elegiveis, excl = monta_painel(pib, vars_, args.queda_min, args.fusao, args.lag_cli)
    n_ep = sum(len(info[p]["episodios"]) for p in elegiveis)
    print("PAINEL DE PAISES - MODELO DE INICIO DE RECESSAO")
    print("Paises: %d (excluidos por falta de acoes/juros desde 2005: %s)" % (len(elegiveis), ", ".join(excl)))
    print("Rotulo: recessao tecnica, queda acumulada minima %.1f%%, fusao de %d trimestre(s) | episodios: %d | emergentes no painel: %s" % (
        args.queda_min, args.fusao, n_ep, ", ".join(p for p in EMERGENTES if p in elegiveis)))
    print("Pesos: cada pais conta igual | CLI defasado %d meses | validacao em tempo real desde 2005" % args.lag_cli)
    if "BRA" not in elegiveis:
        raise RuntimeError("O Brasil nao esta no painel (faltam acoes ou juros de 10 anos desde 2005).")
    em_ok = [p for p in EMERGENTES if p in elegiveis]
    print("Episodios por emergente: " + ", ".join("%s %d" % (p, len(info[p]["episodios"])) for p in em_ok) + " | total emergentes: %d" % sum(len(info[p]["episodios"]) for p in em_ok))
    print("Taxa-base (% de meses fora de recessao em que uma recessao comeca no horizonte):")
    base = {H: P["y%d" % H].dropna() for H in HORIZ}
    base_em = {H: P[P["em"]]["y%d" % H].dropna().mean() for H in HORIZ}
    print("   " + " | ".join("%dm: todos %.1f%% / emergentes %.1f%%" % (H, 100 * base[H].mean(), 100 * base_em[H]) for H in HORIZ))

    # ---------------------------------------------------------------- [1] LOCO
    print("\n" + "=" * 100)
    print("[1] DEIXANDO CADA PAIS DE FORA (o modelo nunca viu o pais que esta sendo testado)")
    print("=" * 100)
    com_slope = sorted(P.dropna(subset=["slope"])["pais"].unique())
    com_cli = sorted(P.dropna(subset=["cli", "dcli6"])["pais"].unique())
    print("Paises com inclinacao da curva: %d | paises com CLI: %d" % (len(com_slope), len(com_cli)))
    res_loco, linhas = {}, []
    for H in HORIZ:
        y = "y%d" % H
        print("   horizonte %dm ..." % H, flush=True)
        ra = loco(P, FEATS["A"], y)
        res_loco[("A", H)] = ra
        r2 = loco(P, FEATS["A+curva"], y, com_slope)
        rb = loco(P, FEATS["B"], y, com_cli)
        res_loco[("A+curva", H)], res_loco[("B", H)] = r2, rb
        for nome_m, df in (("A (todos os paises)", ra), ("A nos paises do CLI", ra[ra["pais"].isin(com_cli)]), ("B (A + CLI)", rb),
                           ("A nos paises da curva", ra[ra["pais"].isin(com_slope)]), ("A + curva", r2)):
            m = metricas(df)
            linhas.append({"horizonte": "%dm" % H, "modelo": nome_m, **m})
    tab1 = pd.DataFrame(linhas)
    print(tab1[["horizonte", "modelo", "n", "pos", "AUC_conjunto", "AUC_medio_pais", "AUC_medio_emergentes", "AUC_BRA", "pos_BRA"]].round(3).to_string(index=False))
    print("   AUC 0,5 = acaso. 'medio pais' = media do AUC de cada pais (so conta pais com ao menos 1 mes positivo e 24 negativos).")
    print("   Comparacao justa: A vs B nos paises do CLI; A vs A+curva nos paises da curva. O CLI e revisado depois de publicado (B tende a ficar otimista).")

    # ---------------------------------------------------------------- [2] fora das crises globais
    print("\n[2] SO FORA DAS CRISES GLOBAIS (2007-09 e 2019-21 retirados do TESTE: o modelo acerta tambem recessoes proprias de cada pais?)")
    lin = []
    for H in HORIZ:
        d = fora_globais(res_loco[("A", H)])
        lin.append({"horizonte": "%dm" % H, **metricas(d)})
    tab2 = pd.DataFrame(lin)
    print(tab2[["horizonte", "n", "pos", "AUC_conjunto", "AUC_medio_pais", "AUC_medio_emergentes", "AUC_BRA", "pos_BRA"]].round(3).to_string(index=False))

    # ---------------------------------------------------------------- [3] cortes por crise global
    print("\n[3] DEIXANDO CADA CRISE GLOBAL DE FORA DO TREINO (treina sem 2007-09, testa em 2007-09; depois sem 2019-21, testa em 2019-21)")
    lin = []
    for H in HORIZ:
        d = cortes_crise(P, FEATS["A"], "y%d" % H, H)
        for c, g in d.groupby("corte"):
            lin.append({"horizonte": "%dm" % H, "corte": c, **metricas(g)})
    tab3 = pd.DataFrame(lin)
    print(tab3[["horizonte", "corte", "n", "pos", "AUC_conjunto", "AUC_medio_pais", "AUC_BRA", "pos_BRA"]].round(3).to_string(index=False))

    # ---------------------------------------------------------------- [4] tempo real
    print("\n[4] EM TEMPO REAL (reestima ano a ano so com o que se sabia ate o fim do ano anterior, desde 2005)")
    lin, res_tr = [], {}
    for H in HORIZ:
        d = tempo_real(P, FEATS["A"], "y%d" % H, H)
        res_tr[H] = d
        lin.append({"horizonte": "%dm" % H, **metricas(d), "AUC_fora_globais": metricas(fora_globais(d))["AUC_conjunto"]})
    tab4 = pd.DataFrame(lin)
    print(tab4[["horizonte", "n", "pos", "AUC_conjunto", "AUC_medio_pais", "AUC_medio_emergentes", "AUC_BRA", "pos_BRA", "AUC_fora_globais"]].round(3).to_string(index=False))

    # ---------------------------------------------------------------- [5] robustez
    print("\n[5] ROBUSTEZ: SEM OS 5 PAISES NAO EMERGENTES MAIS VOLATEIS (treino e teste)")
    vol = pd.Series({p: info[p]["volat"] for p in elegiveis}).sort_values(ascending=False)
    fora = [p for p in vol.index if p not in EMERGENTES][:5]       # nunca retira o Brasil nem os emergentes usados na calibracao
    print("   Retirados (os 5 NAO emergentes mais volateis): %s" % ", ".join(fora))
    P2 = P[~P["pais"].isin(fora)]
    lin = []
    for H in HORIZ:
        m0 = metricas(res_loco[("A", H)][~res_loco[("A", H)]["pais"].isin(fora)])
        m1 = metricas(loco(P2, FEATS["A"], "y%d" % H))
        lin.append({"horizonte": "%dm" % H, "AUC_BRA_com": m0["AUC_BRA"], "AUC_BRA_sem": m1["AUC_BRA"], "AUC_med_emerg_com": m0["AUC_medio_emergentes"],
                    "AUC_med_emerg_sem": m1["AUC_medio_emergentes"], "AUC_conjunto_com": m0["AUC_conjunto"], "AUC_conjunto_sem": m1["AUC_conjunto"]})
    tab5 = pd.DataFrame(lin)
    print(tab5.round(3).to_string(index=False))
    print("   Se os numeros mudam pouco, a conclusao nao depende dos paises mais volateis.")

    # ---------------------------------------------------------------- [6] calibracao e curva do Brasil
    print("\n[6] CALIBRACAO (Platt, com as previsoes fora da amostra dos paises emergentes) E CURVA DO BRASIL")
    cols = FEATS[args.modelo]
    if args.modelo != "A":
        print("   Modelo %s escolhido para a curva: ele usa so os paises com os dados necessarios." % args.modelo)
    ult = P[(P["pais"] == "BRA")].dropna(subset=cols).iloc[-1]
    print("   Ultimo mes de dados do Brasil: %s" % ult["data"].strftime("%Y-%m"))
    cal_tab, linhas = [], []
    rng = np.random.default_rng(7)
    for H in HORIZ:
        y = "y%d" % H
        oof = res_loco[("A", H)] if args.modelo == "A" else loco(P, cols, y, sorted(P.dropna(subset=cols)["pais"].unique()))
        em = oof[oof["em"]]
        if len(em) < 100 or em["y"].sum() < 5:
            print("   AVISO: so %d meses positivos nos emergentes em %dm; a calibracao usa TODOS os paises." % (int(em["y"].sum()), H))
            em = oof
        par = platt(em["p"].values, em["y"].values)
        D = P.dropna(subset=cols + [y])
        mod = ajusta(D, cols, y)
        x = pd.DataFrame([ult[cols].astype(float)])
        p_raw = float(prever(mod, x, cols)[0])
        p_cal = float(aplica_platt(np.array([p_raw]), par)[0])
        bs = []
        paises = list(D["pais"].unique())
        for b in range(args.bootstrap):
            amostra = rng.choice(paises, size=len(paises), replace=True)
            partes = []
            for k, pp in enumerate(amostra):
                g = D[D["pais"] == pp].copy()
                g["pais"] = "%s#%d" % (pp, k)
                partes.append(g)
            Db = pd.concat(partes, ignore_index=True)
            if not _tem_duas_classes(Db, y):
                continue
            bs.append(float(aplica_platt(prever(ajusta(Db, cols, y), x, cols), par)[0]))
        p10, p90 = (np.percentile(bs, 10), np.percentile(bs, 90)) if bs else (np.nan, np.nan)
        cal_em = em.assign(pc=aplica_platt(em["p"].values, par))
        faixas = pd.qcut(cal_em["pc"], 4, duplicates="drop")
        for fx, g in cal_em.groupby(faixas):
            cal_tab.append({"horizonte": "%dm" % H, "faixa_prevista": "%.1f%% a %.1f%%" % (100 * g["pc"].min(), 100 * g["pc"].max()),
                            "prev_media_%": round(100 * g["pc"].mean(), 1), "observado_%": round(100 * g["y"].mean(), 1), "meses": len(g)})
        bra_base = P[(P["pais"] == "BRA")]["y%d" % H].dropna().mean()
        linhas.append({"horizonte": H, "prob_bruta": p_raw, "prob_calibrada": p_cal, "p10": p10, "p90": p90,
                       "taxa_base_emergentes": base_em[H], "taxa_base_Brasil": float(bra_base), "razao_sobre_taxa_base": p_cal / base_em[H] if base_em[H] else np.nan})
    curva = pd.DataFrame(linhas)
    print("\n   CURVA DO BRASIL (probabilidade de uma recessao COMECAR nos proximos H meses; intervalo = bootstrap de paises, %d reamostras)" % args.bootstrap)
    t = curva.copy()
    for c in ("prob_bruta", "prob_calibrada", "p10", "p90", "taxa_base_emergentes", "taxa_base_Brasil"):
        t[c] = (100 * t[c]).round(1)
    t["razao_sobre_taxa_base"] = t["razao_sobre_taxa_base"].round(2)
    print(t.to_string(index=False))
    print("   O intervalo mede a incerteza do modelo (quais paises entram), NAO a da calibracao. 'razao' perto de 1 = o modelo nao ve nada alem da taxa-base.")
    print("\n   TABELA DE CALIBRACAO (emergentes, fora da amostra: previsto x observado, por quartil)")
    print(pd.DataFrame(cal_tab).to_string(index=False))

    # ---------------------------------------------------------------- [7] proposta de publicacao
    print("\n[7] QUAIS HORIZONTES PODEM SER PUBLICADOS? (criterios PROPOSTOS por mim, a combinar com a gerencia)")
    print("   C1: AUC medio dos paises emergentes, deixando o pais de fora >= 0,65")
    print("   C2: AUC com as crises globais retiradas do teste >= 0,60")
    print("   C3: AUC em tempo real (conjunto) >= 0,60")
    lin = []
    for i, H in enumerate(HORIZ):
        c1 = tab1[(tab1["horizonte"] == "%dm" % H) & (tab1["modelo"] == "A (todos os paises)")]["AUC_medio_emergentes"].iloc[0]
        c2 = tab2[tab2["horizonte"] == "%dm" % H]["AUC_conjunto"].iloc[0]
        c3 = tab4[tab4["horizonte"] == "%dm" % H]["AUC_conjunto"].iloc[0]
        ok = (c1 >= 0.65) and (c2 >= 0.60) and (c3 >= 0.60)
        lin.append({"horizonte": "%dm" % H, "C1": round(c1, 3), "C2": round(c2, 3), "C3": round(c3, 3), "veredito": "PUBLICAR" if ok else "so referencia"})
    ver = pd.DataFrame(lin)
    print(ver.to_string(index=False))

    # ---------------------------------------------------------------- arquivos
    a.SAIDA.mkdir(parents=True, exist_ok=True)
    carimbo = datetime.now().strftime("%Y-%m-%d_%H%M")
    arq = a.SAIDA / ("painel_modelo-%s.xlsx" % carimbo)
    ep_lin = [{"pais": p, "primeiro": str(e[0]), "ultimo": str(e[1]), "queda_%": round(e[2], 2)} for p in elegiveis for e in info[p]["episodios"]]
    with pd.ExcelWriter(arq) as w:
        curva.to_excel(w, sheet_name="curva_brasil", index=False)
        tab1.to_excel(w, sheet_name="loco", index=False)
        tab2.to_excel(w, sheet_name="fora_crises_globais", index=False)
        tab3.to_excel(w, sheet_name="cortes_crise", index=False)
        tab4.to_excel(w, sheet_name="tempo_real", index=False)
        tab5.to_excel(w, sheet_name="robustez", index=False)
        pd.DataFrame(cal_tab).to_excel(w, sheet_name="calibracao", index=False)
        ver.to_excel(w, sheet_name="veredito", index=False)
        pd.DataFrame(ep_lin).to_excel(w, sheet_name="episodios", index=False)
    png = a.SAIDA / ("fig_painel_curva_brasil-%s.png" % carimbo)
    figura(curva, png, "Probabilidade de Início de Recessão no Brasil")
    print("\nArquivos gerados:\n  ", arq, "\n  ", png)
    print("Pronto. Copie TODO este texto e cole na conversa.")


def main():
    ap = argparse.ArgumentParser(description="Painel de paises: modelo de inicio de recessao")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for nome_cmd in ("rotulo", "rodar"):
        sp = sub.add_parser(nome_cmd)
        sp.add_argument("--queda-min", type=float, default=1.0, help="queda acumulada minima (%%) para um episodio contar")
        sp.add_argument("--fusao", type=int, default=2, help="trimestres positivos entre episodios que ainda os fundem")
        sp.add_argument("--lag-cli", type=int, default=2, help="defasagem (meses) do CLI")
        if nome_cmd == "rodar":
            sp.add_argument("--bootstrap", type=int, default=30)
            sp.add_argument("--modelo", choices=["A", "A+curva", "B"], default="A")
    args = ap.parse_args()
    try:
        {"rotulo": cmd_rotulo, "rodar": cmd_rodar}[args.cmd](args)
    except RuntimeError as e:
        print("\nPAROU:", e)
        sys.exit(1)


if __name__ == "__main__":
    main()
