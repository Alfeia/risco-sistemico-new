# -*- coding: utf-8 -*-
"""
curva_recessao.py - Curva de probabilidade de recessao (1, 3, 6, 9 e 12 meses) por dois metodos independentes:

  METODO 1 - Mudanca de regime (Markov, Hamilton 1989) sobre a atividade mensal (IBC-Br dessazonalizado):
             o modelo descobre sozinho os regimes de expansao e contracao (sem usar o rotulo de recessao) e a matriz
             de transicao da a chance para qualquer prazo.
  METODO 2 - Probabilidade implicita nas projecoes trimestrais de PIB do Focus: chance de PIB trimestral negativo,
             usando a mediana do Focus e o erro historico do proprio Focus em cada horizonte (so com erros ja conhecidos
             na data, ou seja, em tempo real).
  ROTULO PROPRIO (apoio) - trimestre com PIB negativo (IBGE). Serve, junto com o rotulo oficial, para VALIDAR os metodos.

Comandos (da pasta raiz do projeto, ambiente .venv311; precisa do statsmodels):
  .venv311\\Scripts\\python.exe src\\models\\curva_recessao.py diagnostico    (testa as fontes e mostra o formato dos dados)
  .venv311\\Scripts\\python.exe src\\models\\curva_recessao.py baixar         (IBC-Br, Focus trimestral e PIB do IBGE)
  .venv311\\Scripts\\python.exe src\\models\\curva_recessao.py rotulo         (rotulo proprio de contracao, comparado ao oficial)
  .venv311\\Scripts\\python.exe src\\models\\curva_recessao.py rodar          (curva atual, validacao, Excel e figuras)

Nao altera nenhum arquivo existente. Grava so em atualizacao\\cache\\curva_dados.pkl e atualizacao\\saida\\.

LIMITES: poucos episodios de recessao para validar; o Markov e reestimado ano a ano na validacao (tempo real), mas a
curva atual usa parametros de toda a amostra; no metodo 2 a combinacao entre trimestres supoe erros independentes
(aproximacao); o IBC-Br comeca em 2003.
"""
import argparse
import pickle
import re
import sys
import time
import logging
import warnings
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
sys.path.insert(0, str(Path(__file__).resolve().parent))
import atualiza_risco as a  # noqa: E402

CACHE = a.CACHE / "curva_dados.pkl"
HORIZ = (1, 3, 6, 9, 12)
SGS_IBC_SA = 24364
OLINDA_TRI = "https://olinda.bcb.gov.br/olinda/servico/Expectativas/versao/v1/odata/ExpectativasMercadoTrimestrais"
SIDRA = "https://apisidra.ibge.gov.br/values/t/5932/n1/all/v/%s/p/all/c11255/90707"
SIDRA_QQ, SIDRA_YY = 6564, 6561      # tri contra tri anterior (dessaz.) e contra mesmo tri do ano anterior
OECD_TESTE = "https://sdmx.oecd.org/public/rest/dataflow/OECD.SDD.STES/DSD_STES@DF_CLI/latest"
NAVY, TEAL, GRAY, RED = "#021832", "#2E9C8A", "#A6A6A6", "#EE3550"


# ============================================================================
# DOWNLOAD
# ============================================================================
def _get(url, timeout=120, tent=3):
    import requests
    ult = ""
    for t in range(tent):
        try:
            r = requests.get(url, timeout=timeout)
            if r.status_code >= 400:
                ult = "HTTP %d: %s" % (r.status_code, r.text[:200].replace("\n", " "))
                if r.status_code == 400:
                    break
                time.sleep(3 * (t + 1))
                continue
            return r, ""
        except Exception as e:  # noqa
            ult = str(e)[:200]
            if "getaddrinfo" in ult or "NameResolution" in ult:
                break
            time.sleep(3 * (t + 1))
    return None, ult


def _url_odata(base, filtro, topo, skip):
    from urllib.parse import quote
    return "%s?$top=%d&$skip=%d&$format=json&$filter=%s" % (base, topo, skip, quote(filtro, safe="'"))


def baixa_focus_tri():
    partes, skip, topo = [], 0, 10000
    while True:
        r, erro = _get(_url_odata(OLINDA_TRI, "Indicador eq 'PIB Total'", topo, skip))
        if r is None:
            raise RuntimeError("Focus trimestral: %s" % erro)
        df = pd.DataFrame(r.json().get("value", []))
        if len(df) == 0:
            break
        partes.append(df)
        if len(df) < topo or skip > 800000:
            break
        skip += topo
    if not partes:
        raise RuntimeError("Focus trimestral sem dados para 'PIB Total'")
    return pd.concat(partes, ignore_index=True)


def baixa_sidra(var):
    r, erro = _get(SIDRA % var)
    if r is None:
        raise RuntimeError("IBGE/SIDRA variavel %s: %s" % (var, erro))
    js = r.json()
    out = {}
    for row in js[1:]:
        per = None
        for k, v in row.items():
            if k.endswith("C") and isinstance(v, str) and re.fullmatch(r"\d{4}0[1-4]", v):
                per = v
        try:
            val = float(str(row.get("V", "")).replace(",", "."))
        except ValueError:
            continue
        if per:
            out[pd.Period(year=int(per[:4]), quarter=int(per[-1]), freq="Q")] = val
    if not out:
        raise RuntimeError("IBGE/SIDRA variavel %s: resposta sem valores reconheciveis" % var)
    return pd.Series(out).sort_index()


def baixa_ibc():
    from bcb import sgs
    x = sgs.get({"v": SGS_IBC_SA}, start="2002-01-01")
    return a.mensal(x["v"]).astype(float)


def cmd_baixar(args):
    dados = {}
    if CACHE.exists():
        with open(CACHE, "rb") as f:
            dados = pickle.load(f)
    st = []
    for nome, fn in (("ibc", baixa_ibc), ("focus", baixa_focus_tri),
                     ("pib_qq", lambda: baixa_sidra(SIDRA_QQ)), ("pib_yy", lambda: baixa_sidra(SIDRA_YY))):
        try:
            v = fn()
            dados[nome] = v
            st.append((nome, "baixado agora", len(v)))
        except Exception as e:  # noqa
            st.append((nome, "FALHOU (%s)%s" % (str(e)[:120], " - mantida copia antiga" if nome in dados else ""), len(dados.get(nome, []))))
    a.CACHE.mkdir(parents=True, exist_ok=True)
    with open(CACHE, "wb") as f:
        pickle.dump(dados, f)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_colwidth", 140)
    print(pd.DataFrame(st, columns=["dado", "status", "linhas"]).to_string(index=False))
    if "ibc" in dados:
        print("\nIBC-Br dessazonalizado (SGS %d): %s a %s | ultimos: %s" % (SGS_IBC_SA, dados["ibc"].index.min().strftime("%Y-%m"),
              dados["ibc"].index.max().strftime("%Y-%m"), ", ".join("%.2f" % v for v in dados["ibc"].tail(3))))
    if "pib_qq" in dados:
        q = dados["pib_qq"]
        print("PIB tri/tri anterior (IBGE): %s a %s | ultimos 4: %s" % (q.index.min(), q.index.max(),
              ", ".join("%s: %.1f%%" % (k, v) for k, v in q.tail(4).items())))
        print("   CONFERENCIA: 2026T3 deve ser -0,4%% (IBGE, dez/2026). Valor obtido: %s" %
              ("%.1f%%" % q.get(pd.Period("2026Q3")) if pd.Period("2026Q3") in q.index else "nao encontrado"))
    if "focus" in dados:
        f = dados["focus"]
        print("Focus trimestral: colunas %s" % list(f.columns))
        print("   exemplos de DataReferencia: %s" % list(f["DataReferencia"].astype(str).unique()[:6]))
    print("\nCopia local:", CACHE)
    print("Pronto. Copie TODO este texto e cole na conversa.")


def cmd_diagnostico(args):
    print("DIAGNOSTICO DAS FONTES (so consulta, nada e gravado)")
    for nome, url in (("Focus trimestral (BC)", _url_odata(OLINDA_TRI, "Indicador eq 'PIB Total'", 3, 0)),
                      ("PIB trimestral (IBGE/SIDRA)", SIDRA % SIDRA_QQ),
                      ("OCDE (para o painel de paises)", OECD_TESTE)):
        r, erro = _get(url, timeout=60, tent=1)
        if r is None:
            print("  %-32s FALHOU: %s" % (nome, erro[:160]))
        else:
            print("  %-32s OK (status %d, %d bytes) | %s" % (nome, r.status_code, len(r.content), r.text[:160].replace("\n", " ")))
    try:
        s = baixa_ibc()
        print("  %-32s OK | %s a %s" % ("IBC-Br (SGS %d)" % SGS_IBC_SA, s.index.min().strftime("%Y-%m"), s.index.max().strftime("%Y-%m")))
    except Exception as e:  # noqa
        print("  %-32s FALHOU: %s" % ("IBC-Br (SGS %d)" % SGS_IBC_SA, str(e)[:160]))
    try:
        import statsmodels
        print("  statsmodels instalado: versao %s" % statsmodels.__version__)
    except Exception:  # noqa
        print("  statsmodels NAO instalado. Rode: .venv\\Scripts\\uv.exe pip install --python .venv311\\Scripts\\python.exe statsmodels")
    print("Pronto. Copie TODO este texto e cole na conversa.")


# ============================================================================
# ROTULOS E EVENTOS
# ============================================================================
def le_rec():
    r = pd.read_excel(a.RAW / "recessao_br.xlsx")
    col = [c for c in r.columns if c != "Data"][0]
    r["Data"] = pd.to_datetime(r["Data"])
    y = r.set_index("Data")[col].sort_index()
    return y[~y.index.duplicated(keep="last")].astype(int)


def quarters_in(m, H):
    """Trimestres que tem algum mes em (m, m+H]."""
    meses = pd.date_range(m + pd.DateOffset(months=1), periods=H, freq="MS")
    return sorted(set(pd.PeriodIndex(meses, freq="Q")))


def meses_ate_inicio(meses, rec):
    """Meses ate o proximo inicio de recessao oficial (nan se nao houver)."""
    ini = [m for m in rec.index if rec[m] == 1 and rec.get(m - pd.DateOffset(months=1), 0) == 0]
    out = []
    for m in meses:
        fut = [(i.year - m.year) * 12 + i.month - m.month for i in ini if i > m]
        out.append(min(fut) if fut else np.nan)
    return pd.Series(out, index=meses)


def evento_pib(meses, pib_qq, H):
    out = pd.Series(np.nan, index=meses)
    for m in meses:
        qs = quarters_in(m, H)
        if all(q in pib_qq.index for q in qs):
            out[m] = float(any(pib_qq[q] < 0 for q in qs))
    return out


def evento_oficial(meses, rec, H):
    out = pd.Series(np.nan, index=meses)
    for m in meses:
        fut = pd.date_range(m + pd.DateOffset(months=1), periods=H, freq="MS")
        if fut[-1] <= rec.index.max():
            out[m] = float(rec.reindex(fut).fillna(0).max())
    return out


def auc(y, s):
    from sklearn.metrics import roc_auc_score
    z = pd.concat([y, s], axis=1).dropna()
    if len(z) < 12 or z.iloc[:, 0].nunique() < 2:
        return np.nan
    return float(roc_auc_score(z.iloc[:, 0], z.iloc[:, 1]))


def brier(y, s):
    z = pd.concat([y, s], axis=1).dropna()
    return float(((z.iloc[:, 1] - z.iloc[:, 0]) ** 2).mean()) if len(z) else np.nan


# ============================================================================
# METODO 1 - MARKOV
# ============================================================================
def serie_markov(ibc):
    y = 100 * (np.log(ibc) - np.log(ibc.shift(3))) / 3     # crescimento medio mensal dos ultimos 3 meses
    return y.dropna()


def ajusta_markov(y):
    from statsmodels.tsa.regime_switching.markov_regression import MarkovRegression
    mod = MarkovRegression(y, k_regimes=2, trend="c", switching_variance=True)
    res = mod.fit(search_reps=20, disp=False)
    return mod, np.asarray(res.params)


def info_regimes(mod, params):
    nomes = mod.param_names
    const = [params[nomes.index("const[%d]" % i)] for i in range(2)]
    c = int(np.argmin(const))
    T = mod.regime_transition_matrix(params)[:, :, 0]      # T[i, j] = P(s_t = i | s_{t-1} = j)
    return c, 1 - c, T, const


def filtra(y, params):
    from statsmodels.tsa.regime_switching.markov_regression import MarkovRegression
    mod = MarkovRegression(y, k_regimes=2, trend="c", switching_variance=True)
    r = mod.filter(params)
    pr = np.asarray(r.filtered_marginal_probabilities)
    return mod, pr


def curva_markov(pi, T, c, e):
    """pi = probabilidades filtradas no mes t. Devolve P(algum mes de contracao em t+1..t+H) para cada H."""
    pi = np.asarray(pi, float)
    out = {}
    for H in HORIZ:
        p_sem = (pi[e] * T[e, e] + pi[c] * T[e, c]) * T[e, e] ** (H - 1)
        out[H] = float(np.clip(1 - p_sem, 0, 1))
    return out


def markov_tempo_real(y, primeiro_ano=2010, min_meses=48):
    """Reestima os parametros com dados ate dez do ano anterior e filtra o ano seguinte (sem olhar o futuro)."""
    linhas = []
    for Y in range(primeiro_ano, y.index.max().year + 1):
        tr = y.loc[:"%d-12-01" % (Y - 1)]
        if len(tr) < min_meses:
            continue
        try:
            mod0, params = ajusta_markov(tr)
        except Exception:  # noqa
            continue
        c, e, T, _ = info_regimes(mod0, params)
        sub = y.loc[:"%d-12-01" % Y]
        _, pr = filtra(sub, params)
        for i, m in enumerate(sub.index):
            if m.year == Y:
                linhas.append({"Data": m, "p_contracao": pr[i, c], **{"H%d" % H: v for H, v in curva_markov(pr[i], T, c, e).items()}})
    return pd.DataFrame(linhas).set_index("Data") if linhas else pd.DataFrame()



def features_tvtp():
    arq = a.CACHE / "antecedentes.pkl"
    if not arq.exists():
        raise RuntimeError("Nao achei %s (variaveis antecedentes). Rode: modelo_v3.py baixar" % arq.name)
    with open(arq, "rb") as f:
        ant = pickle.load(f)
    F = {}
    if "VIX" in ant:
        F["vix"] = ant["VIX"]
    if "EWZ" in ant:
        F["ewz_ret6"] = np.log(ant["EWZ"] / ant["EWZ"].shift(6))
    if "USDBRL" in ant:
        F["brl_ret6"] = np.log(ant["USDBRL"] / ant["USDBRL"].shift(6))
    if not F:
        raise RuntimeError("Sem VIX, EWZ ou USDBRL no cache de antecedentes.")
    return pd.DataFrame(F).shift(1)       # defasagem de 1 mes: so usa o que ja se sabia


def _silencia_statsmodels():
    try:
        from statsmodels.tools.sm_exceptions import ConvergenceWarning, ValueWarning
        warnings.simplefilter("ignore", ConvergenceWarning)
        warnings.simplefilter("ignore", ValueWarning)
    except Exception:  # noqa
        pass


def _fit_tvtp(mod):
    """Ajusta e diz se o ajuste e confiavel: convergiu e coeficientes da transicao em faixa plausivel (variaveis padronizadas)."""
    _silencia_statsmodels()
    res = mod.fit(search_reps=10, disp=False, maxiter=300)
    params = np.asarray(res.params)
    conv = bool(getattr(res, "mle_retvals", {}).get("converged", True)) if isinstance(getattr(res, "mle_retvals", None), dict) else True
    tv = [v for n, v in zip(mod.param_names, params) if "tvtp" in n.lower()]
    plausivel = (max(abs(x) for x in tv) < 25) if tv else True
    return params, (conv and plausivel)


def _tvtp_modelo(y, Zc):
    from statsmodels.tsa.regime_switching.markov_regression import MarkovRegression
    return MarkovRegression(y, k_regimes=2, trend="c", switching_variance=True, exog_tvtp=Zc)


def _consts(mod, params):
    nomes = mod.param_names
    const = [params[nomes.index("const[%d]" % i)] for i in range(2)]
    c = int(np.argmin(const))
    return c, 1 - c


def markov_tvtp_tempo_real(y, Z, primeiro_ano=2012):
    import statsmodels.api as sm
    linhas, nao_conv = [], []
    for Y in range(primeiro_ano, y.index.max().year + 1):
        tr_idx = y.index[y.index.year <= Y - 1]
        Ztr = Z.reindex(tr_idx).dropna()
        ytr = y.reindex(Ztr.index)
        if len(ytr) < 84:
            continue
        mu, sd = Ztr.mean(), Ztr.std().replace(0, 1)
        try:
            mod0 = _tvtp_modelo(ytr, sm.add_constant((Ztr - mu) / sd, has_constant="add"))
            params, ok_fit = _fit_tvtp(mod0)
            if not ok_fit:
                nao_conv.append(Y)
                continue
            c, e = _consts(mod0, params)
            Zs = ((Z - mu) / sd).reindex(y.index[y.index.year <= Y]).dropna()
            ys = y.reindex(Zs.index)
            mod = _tvtp_modelo(ys, sm.add_constant(Zs, has_constant="add"))
            r = mod.filter(params)
            pr = np.asarray(r.filtered_marginal_probabilities)
            T = np.asarray(mod.regime_transition_matrix(params))
        except Exception:  # noqa
            continue
        for i, m in enumerate(ys.index):
            if m.year == Y:
                linhas.append({"Data": m, **{"H%d" % H: v for H, v in curva_markov(pr[i], T[:, :, i], c, e).items()}})
    if nao_conv:
        print("  TVTP: ajuste nao convergiu (ou coeficientes instaveis) em %d ano(s): %s" % (len(nao_conv), ", ".join(map(str, nao_conv))))
    return pd.DataFrame(linhas).set_index("Data") if linhas else pd.DataFrame()


def curva_atual_tvtp(y, Z):
    import statsmodels.api as sm
    Zc = Z.reindex(y.index).dropna()
    ys = y.reindex(Zc.index)
    mu, sd = Zc.mean(), Zc.std().replace(0, 1)
    mod = _tvtp_modelo(ys, sm.add_constant((Zc - mu) / sd, has_constant="add"))
    params, ok_fit = _fit_tvtp(mod)
    if not ok_fit:
        raise RuntimeError("o ajuste do Markov com indicadores antecedentes NAO convergiu (coeficientes instaveis). Resultado descartado.")
    c, e = _consts(mod, params)
    r = mod.filter(params)
    pr = np.asarray(r.filtered_marginal_probabilities)
    T = np.asarray(mod.regime_transition_matrix(params))
    return curva_markov(pr[-1], T[:, :, -1], c, e), pd.Series(params, index=mod.param_names), ys.index[-1]

# ============================================================================
# METODO 2 - FOCUS
# ============================================================================
def parse_trimestre(s):
    s = str(s)
    m = re.search(r"(\d{4})\D{0,3}T?([1-4])\b", s)
    if m and len(m.group(1)) == 4:
        return pd.Period(year=int(m.group(1)), quarter=int(m.group(2)), freq="Q")
    m = re.search(r"\b([1-4])\D{1,3}(\d{4})", s)
    if m:
        return pd.Period(year=int(m.group(2)), quarter=int(m.group(1)), freq="Q")
    return None


def prepara_focus(f):
    f = f.copy()
    if "baseCalculo" in f.columns:
        f = f[pd.to_numeric(f["baseCalculo"], errors="coerce") == 0]
    f["Data"] = pd.to_datetime(f["Data"], errors="coerce")
    f["Q"] = f["DataReferencia"].map(parse_trimestre)
    f["Mediana"] = pd.to_numeric(f["Mediana"], errors="coerce")
    f = f.dropna(subset=["Data", "Q", "Mediana"]).sort_values("Data")
    f["mes"] = f["Data"].dt.to_period("M").dt.to_timestamp()
    g = f.groupby(["mes", "Q"])["Mediana"].last().reset_index()      # ultima pesquisa de cada mes
    g["qm"] = pd.PeriodIndex(g["mes"], freq="Q")
    g["h"] = [(q - qm).n for q, qm in zip(g["Q"], g["qm"])]
    return g


def detecta_convencao(g, qq, yy):
    """A mediana do Focus para o trimestre Q e variacao contra o trimestre anterior ou contra o mesmo trimestre do ano anterior?"""
    fim = g[g["h"] == -1].groupby("Q")["Mediana"].last()      # ultima leitura antes da divulgacao
    if len(fim) < 6:
        fim = g.groupby("Q")["Mediana"].last()
    c_qq = (fim - qq.reindex(fim.index)).abs().dropna()
    c_yy = (fim - yy.reindex(fim.index)).abs().dropna()
    conv = "qq" if (len(c_qq) and (not len(c_yy) or c_qq.mean() <= c_yy.mean())) else "yy"
    tab = pd.DataFrame({"focus_final": fim, "realizado_tri_ant": qq.reindex(fim.index), "realizado_ano_ant": yy.reindex(fim.index)}).dropna().tail(8)
    return conv, tab, (c_qq.mean() if len(c_qq) else np.nan, c_yy.mean() if len(c_yy) else np.nan)


def focus_probabilidades(g, real):
    """P(variacao do PIB do trimestre Q < 0) em cada mes: distribuicao EMPIRICA dos erros passados do Focus no mesmo
    horizonte (so trimestres ja divulgados na data). Nao supoe normalidade: os erros de 2020 pesam na cauda."""
    g = g.copy()
    g["real"] = g["Q"].map(real)
    g["erro"] = g["real"] - g["Mediana"]
    g["conhecido_em"] = [(q.end_time.to_period("M") + 3).to_timestamp() for q in g["Q"]]
    p = []
    for _, r in g.iterrows():
        hist = g[(g["h"] == r["h"]) & (g["conhecido_em"] <= r["mes"]) & g["erro"].notna()]
        if len(hist) < 12:
            p.append(np.nan)
            continue
        # P(mediana + erro < 0); suaviza com 0,5 observacao para nao dar 0% ou 100% exatos
        p.append(float(((hist["erro"] < -r["Mediana"]).sum() + 0.5) / (len(hist) + 1)))
    g["p_neg"] = p
    return g


def curva_focus(g):
    """Curva por mes. Os erros do Focus em trimestres vizinhos sao muito correlacionados, entao ha dois limites:
    H = supondo erros independentes (limite SUPERIOR) e M = erros totalmente correlacionados, isto e, a maior
    probabilidade individual dos trimestres do horizonte (limite INFERIOR). A realidade fica entre os dois."""
    linhas = []
    for m, sub in g.groupby("mes"):
        pq = sub.set_index("Q")["p_neg"]
        row = {"Data": m}
        for H in HORIZ:
            qs = quarters_in(m, H)
            vals = [pq.get(q, np.nan) for q in qs]
            ok = bool(vals) and not any(pd.isna(vals))
            row["H%d" % H] = (1 - np.prod([1 - v for v in vals])) if ok else np.nan
            row["M%d" % H] = max(vals) if ok else np.nan
        linhas.append(row)
    return pd.DataFrame(linhas).set_index("Data")


# ============================================================================
# ROTULO PROPRIO DE CONTRACAO (datacao por regra objetiva sobre o IBC-Br)
# ============================================================================
JANELA_PICO = 6        # um pico (vale) e o maior (menor) valor em +-6 meses
FASE_MIN = 6           # duracao minima de uma contracao ou expansao (meses)
QUEDA_MIN = 1.5        # queda minima do pico ao vale (%), na media movel de 3 meses
QUEDA_EXCECAO = 3.0    # fase mais curta que FASE_MIN e aceita se a variacao for de pelo menos 3% (quedas bruscas, como 2008)
QUEDA_TEMPO_REAL = 1.0 # sinal em tempo real: media de 3 meses X% abaixo do maximo dos 12 meses anteriores


def _pontos_de_virada(v, idx, janela=JANELA_PICO):
    pts = []
    for i in range(janela, len(v) - janela):
        w = v[i - janela:i + janela + 1]
        if v[i] == w.max():
            pts.append((i, "P"))
        elif v[i] == w.min():
            pts.append((i, "V"))
    return pts


def _alterna(pts, v):
    out = []
    for i, t in pts:
        if out and out[-1][1] == t:
            j = out[-1][0]
            if (t == "P" and v[i] > v[j]) or (t == "V" and v[i] < v[j]):
                out[-1] = (i, t)
        else:
            out.append((i, t))
    return out


def data_contracoes(ibc, queda_min=QUEDA_MIN, fase_min=FASE_MIN, queda_excecao=QUEDA_EXCECAO):
    """Datacao tipo Bry-Boschan simplificada sobre a media movel de 3 meses do IBC-Br (em log).
    Devolve (lista de episodios (pico, vale, queda %), serie mensal 0/1, ultimo mes com datacao confirmada)."""
    mm = np.log(ibc).rolling(3).mean().dropna()
    v, idx = mm.values, mm.index
    pts = _alterna(_pontos_de_virada(v, idx), v)
    mudou = True
    while mudou and len(pts) > 1:
        mudou = False
        # fase curta ou queda pequena: remove o par pico-vale mais fraco
        piores = []
        for k in range(len(pts) - 1):
            (i, t), (j, u) = pts[k], pts[k + 1]
            amp = abs(v[i] - v[j]) * 100
            curto = (j - i) < fase_min and amp < queda_excecao
            raso = (t == "P" and u == "V" and amp < queda_min)
            if curto or raso:
                piores.append((amp, k))
        if piores:
            _, k = min(piores)
            pts = _alterna(pts[:k] + pts[k + 2:], v)
            mudou = True
    eps = []
    for k in range(len(pts) - 1):
        (i, t), (j, u) = pts[k], pts[k + 1]
        if t == "P" and u == "V":
            eps.append((idx[i], idx[j], (1 - np.exp(v[j] - v[i])) * 100))
    rot = pd.Series(0, index=idx)
    for pk, vl, _ in eps:
        rot[(rot.index > pk) & (rot.index <= vl)] = 1
    confirmado_ate = idx[-1 - JANELA_PICO] if len(idx) > JANELA_PICO else idx[-1]
    # contracao em curso ainda sem vale: depois do ultimo pico, se a queda ja passou do minimo
    status = "expansao"
    if pts and pts[-1][1] == "P":
        i = pts[-1][0]
        queda = (1 - np.exp(v[-1] - v[i])) * 100
        if queda >= queda_min:
            rot[rot.index > idx[i]] = 1
            status = "contracao em curso desde %s (queda de %.1f%% ate agora, provisoria)" % (idx[i].strftime("%Y-%m"), queda)
        else:
            if queda <= 0:
                status = "expansao (atividade %.1f%% acima do ultimo pico datado, em %s)" % (-queda, idx[i].strftime("%Y-%m"))
            else:
                status = "ultimo pico em %s; queda de %.1f%% ate agora (abaixo do minimo de %.1f%% para contar como contracao)" % (idx[i].strftime("%Y-%m"), queda, queda_min)
    return eps, rot, confirmado_ate, status


def sinal_tempo_real(ibc, limite=QUEDA_TEMPO_REAL):
    mm = ibc.rolling(3).mean()
    dd = (mm / mm.rolling(12).max() - 1) * 100      # distancia do maximo dos ultimos 12 meses (<= 0)
    return dd, (dd <= -limite).astype(float).where(dd.notna())


def evento_proprio(meses, rot, confirmado_ate, H):
    out = pd.Series(np.nan, index=meses)
    for m in meses:
        fut = pd.date_range(m + pd.DateOffset(months=1), periods=H, freq="MS")
        if fut[-1] <= confirmado_ate:
            out[m] = float(rot.reindex(fut).fillna(0).max())
    return out


def compara_com_oficial(rot, rec, ini, fim):
    a_ = rot.loc[ini:fim]
    b_ = rec.reindex(a_.index)
    m = b_.notna()
    a_, b_ = a_[m], b_[m]
    conc = float((a_ == b_).mean() * 100) if len(a_) else np.nan
    cap = float((a_[b_ == 1] == 1).mean() * 100) if (b_ == 1).any() else np.nan
    fa = float((a_[b_ == 0] == 1).mean() * 100) if (b_ == 0).any() else np.nan
    return conc, cap, fa


def figura_rotulo(ibc, rot, rec, caminho):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.style.use("default")
    plt.rcParams.update({"font.family": ["Arial", "Liberation Sans", "DejaVu Sans"], "font.size": 11, "text.color": "#595959",
                         "xtick.color": "#595959", "ytick.color": "#595959"})
    fig, ax = plt.subplots(figsize=(10.5, 4.8))
    mm = ibc.rolling(3).mean()
    def faixas(serie, y0, y1, cor, alpha, rotulo):
        on, ini, prim = False, None, True
        for m, v in serie.items():
            if v == 1 and not on:
                ini, on = m, True
            if v != 1 and on:
                ax.axvspan(ini, m, ymin=y0, ymax=y1, color=cor, alpha=alpha, lw=0, label=rotulo if prim else None)
                on, prim = False, False
        if on:
            ax.axvspan(ini, serie.index[-1], ymin=y0, ymax=y1, color=cor, alpha=alpha, lw=0, label=rotulo if prim else None)
    faixas(rec.reindex(mm.index).fillna(0), 0.5, 1.0, GRAY, 0.45, "Recessão oficial")
    faixas(rot.reindex(mm.index).fillna(0), 0.0, 0.5, RED, 0.30, "Contração (rótulo próprio)")
    ax.plot(mm.index, mm.values, color=NAVY, lw=2, label="IBC-Br (média de 3 meses)")
    for s_ in ax.spines.values():
        s_.set_visible(False)
    ax.grid(axis="y", color="#D9D9D9")
    ax.set_axisbelow(True)
    ax.tick_params(length=0)
    ax.set_title("Atividade Econômica e Períodos de Contração", fontsize=15, color="#595959", pad=14)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.08), ncol=3, frameon=False, fontsize=10)
    fig.tight_layout()
    fig.savefig(caminho, dpi=200)
    plt.close(fig)


def cmd_rotulo(args):
    if not CACHE.exists():
        raise RuntimeError("Nao achei %s. Rode antes: curva_recessao.py baixar" % CACHE.name)
    with open(CACHE, "rb") as f:
        dados = pickle.load(f)
    if "ibc" not in dados:
        raise RuntimeError("Falta o IBC-Br na copia local. Rode de novo: curva_recessao.py baixar")
    ibc, rec = dados["ibc"], le_rec()
    pd.set_option("display.width", 250)
    eps, rot, conf, status = data_contracoes(ibc)
    print("ROTULO PROPRIO DE CONTRACAO (IBC-Br dessazonalizado, media movel de 3 meses)")
    print("Regra: pico/vale = maior/menor valor em +-%d meses | fase minima %d meses (ou queda de %.1f%%+) | queda minima do pico ao vale %.1f%%" %
          (JANELA_PICO, FASE_MIN, QUEDA_EXCECAO, QUEDA_MIN))
    print("IBC-Br de %s a %s | datacao confirmada ate %s (os ultimos %d meses dependem de dados futuros)" %
          (ibc.index.min().strftime("%Y-%m"), ibc.index.max().strftime("%Y-%m"), conf.strftime("%Y-%m"), JANELA_PICO))
    print("\n[1] EPISODIOS DE CONTRACAO ENCONTRADOS")
    t = pd.DataFrame([(pk.strftime("%Y-%m"), vl.strftime("%Y-%m"), (vl.year - pk.year) * 12 + vl.month - pk.month, round(q, 1)) for pk, vl, q in eps],
                     columns=["pico", "vale", "meses", "queda_%"])
    print(t.to_string(index=False) if len(t) else "  nenhum")
    print("  Situacao atual: %s" % status)
    print("\n[2] COMPARACAO COM AS RECESSOES OFICIAIS (%s a %s)" % (rot.index.min().strftime("%Y-%m"), rec.index.max().strftime("%Y-%m")))
    of = []
    ini = None
    for m, v in rec.loc[rot.index.min():].items():
        if v == 1 and ini is None:
            ini = m
        if v != 1 and ini is not None:
            of.append((ini, prev))
            ini = None
        prev = m
    if ini is not None:
        of.append((ini, prev))
    for s0, e0 in of:
        hit = [e for e in eps if e[0] <= e0 and e[1] >= s0]
        nota = " (o IBC-Br comeca perto desse episodio: nao ha pico anterior para datar)" if (not hit and s0 <= ibc.index.min() + pd.DateOffset(months=JANELA_PICO + 3)) else ""
        print("  Oficial %s a %s -> %s%s" % (s0.strftime("%Y-%m"), e0.strftime("%Y-%m"),
              "; ".join("proprio %s a %s" % (p.strftime("%Y-%m"), v.strftime("%Y-%m")) for p, v, _ in hit) or "NAO captado", nota))
    extra = [e for e in eps if not any(e[0] <= e0 and e[1] >= s0 for s0, e0 in of) and e[0] <= rec.index.max()]
    print("  Contracoes proprias sem recessao oficial: %s" % ("; ".join("%s a %s (queda %.1f%%)" % (p.strftime("%Y-%m"), v.strftime("%Y-%m"), q) for p, v, q in extra) or "nenhuma"))
    conc, cap, fa = compara_com_oficial(rot, rec, rot.index.min(), min(conf, rec.index.max()))
    print("  Meses classificados igual: %.1f%% | meses de recessao oficial captados: %.1f%% | meses marcados fora de recessao oficial: %.1f%%" % (conc, cap, fa))
    print("\n[3] SENSIBILIDADE DA REGRA (queda minima e fase minima; excecao de amplitude de %.1f%% mantida)" % QUEDA_EXCECAO)
    lin = []
    for fmin in (4, 5, 6):
        for qmin in (1.0, 1.5, 2.0, 3.0):
            e2, r2, c2, _ = data_contracoes(ibc, queda_min=qmin, fase_min=fmin)
            cc, cp, ff = compara_com_oficial(r2, rec, r2.index.min(), min(c2, rec.index.max()))
            lin.append({"fase_min": fmin, "queda_min_%": qmin, "episodios": len(e2), "igual_%": round(cc, 1),
                        "captados_%": round(cp, 1), "fora_oficial_%": round(ff, 1),
                        "picos": ", ".join(p.strftime("%Y-%m") for p, _, _ in e2)})
    e3, r3, c3, _ = data_contracoes(ibc, queda_excecao=999)
    cc, cp, ff = compara_com_oficial(r3, rec, r3.index.min(), min(c3, rec.index.max()))
    lin.append({"fase_min": "%d sem excecao" % FASE_MIN, "queda_min_%": QUEDA_MIN, "episodios": len(e3), "igual_%": round(cc, 1),
                "captados_%": round(cp, 1), "fora_oficial_%": round(ff, 1), "picos": ", ".join(p.strftime("%Y-%m") for p, _, _ in e3)})
    pd.set_option("display.max_colwidth", 80)
    print(pd.DataFrame(lin).to_string(index=False))
    dd, sinal = sinal_tempo_real(ibc)
    print("\n[4] SINAL EM TEMPO REAL (media de 3 meses vs maximo dos 12 meses anteriores; aciona em -%.1f%%)" % QUEDA_TEMPO_REAL)
    tt = pd.DataFrame({"distancia_do_max12m_%": dd.round(2), "sinal": sinal}).tail(8)
    tt.index = tt.index.strftime("%Y-%m")
    print(tt.to_string())
    a.SAIDA.mkdir(parents=True, exist_ok=True)
    carimbo = datetime.now().strftime("%Y-%m-%d_%H%M")
    arq = a.SAIDA / ("rotulo_contracao-%s.xlsx" % carimbo)
    with pd.ExcelWriter(arq) as w:
        pd.DataFrame({"Data": rot.index.date, "contracao_propria": rot.values, "recessao_oficial": rec.reindex(rot.index).values,
                      "distancia_do_max12m_%": dd.reindex(rot.index).values}).to_excel(w, sheet_name="rotulo_mensal", index=False)
        t.to_excel(w, sheet_name="episodios", index=False)
        pd.DataFrame(lin).to_excel(w, sheet_name="sensibilidade", index=False)
    png = a.SAIDA / ("fig_rotulo_contracao-%s.png" % carimbo)
    figura_rotulo(ibc, rot, rec, png)
    print("\nArquivos gerados:\n  ", arq, "\n  ", png)
    print("Pronto. Copie TODO este texto e cole na conversa.")

# ============================================================================
# RODAR
# ============================================================================
def figura_curva(atual, caminho, titulo):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.style.use("default")
    plt.rcParams.update({"font.family": ["Arial", "Liberation Sans", "DejaVu Sans"], "font.size": 11, "text.color": "#595959",
                         "xtick.color": "#595959", "ytick.color": "#595959"})
    fig, ax = plt.subplots(figsize=(10.5, 4.8))
    x = np.arange(len(HORIZ))
    nomes = []
    for (n, _H) in atual:
        if n not in nomes and "limite superior" not in n:
            nomes.append(n)
    paleta = {"Mudança de regime (atividade)": NAVY, "Mudança de regime com indicadores antecedentes": "#4A6FA5", "Focus (expectativas)": TEAL, "Combinado": GRAY}
    cols = [(n, paleta.get(n, GRAY)) for n in nomes]
    w = 0.8 / max(len(cols), 1)
    for k, (nome, cor) in enumerate(cols):
        off = (k - (len(cols) - 1) / 2) * w
        v = [atual.get((nome, H), np.nan) for H in HORIZ]
        ax.bar(x + off, [0 if pd.isna(t) else t * 100 for t in v], w, color=cor, label=nome, edgecolor="none")
        for i, t in enumerate(v):
            if not pd.isna(t):
                ax.text(x[i] + off, t * 100 + 1, ("%.0f%%" % (t * 100)), ha="center", fontsize=8.5, color="#404040")
    ax.set_xticks(x)
    ax.set_xticklabels(["%d %s" % (H, "mês" if H == 1 else "meses") for H in HORIZ])
    ax.set_ylim(0, 100)
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: "%d%%" % v))
    for s in ax.spines.values():
        s.set_visible(False)
    ax.grid(axis="y", color="#D9D9D9")
    ax.set_axisbelow(True)
    ax.tick_params(length=0)
    ax.set_title(titulo, fontsize=15, color="#595959", pad=14)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.08), ncol=2, frameon=False, fontsize=10)
    fig.tight_layout()
    fig.savefig(caminho, dpi=200)
    plt.close(fig)


def cmd_rodar(args):
    if not CACHE.exists():
        raise RuntimeError("Nao achei %s. Rode antes: curva_recessao.py baixar" % CACHE.name)
    with open(CACHE, "rb") as f:
        dados = pickle.load(f)
    for k in ("ibc", "pib_qq"):
        if k not in dados:
            raise RuntimeError("Falta '%s' na copia local. Rode de novo: curva_recessao.py baixar" % k)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    _silencia_statsmodels()
    rec = le_rec()
    ibc, qq, yy = dados["ibc"], dados["pib_qq"], dados.get("pib_yy", pd.Series(dtype=float))
    print("CURVA DE PROBABILIDADE DE RECESSAO - 1, 3, 6, 9 e 12 meses")
    print("IBC-Br: %s a %s | PIB trimestral: %s a %s | rotulo oficial ate %s" % (
        ibc.index.min().strftime("%Y-%m"), ibc.index.max().strftime("%Y-%m"), qq.index.min(), qq.index.max(), rec.index.max().strftime("%Y-%m")))
    neg = [str(q) for q, v in qq.items() if v < 0 and q.year >= 2003]
    print("Trimestres com PIB negativo desde 2003 (rotulo proprio): %d -> %s" % (len(neg), ", ".join(neg)))

    # ---------------------------------------------------------- METODO 1
    y = serie_markov(ibc)
    mod, params = ajusta_markov(y)
    c, e, T, const = info_regimes(mod, params)
    _, pr = filtra(y, params)
    p_c = pd.Series(pr[:, c], index=y.index)
    print("\n[1] MUDANCA DE REGIME (IBC-Br, crescimento medio mensal de 3 meses)")
    print("  Regime de contracao: media %.2f%% ao mes | expansao: %.2f%% ao mes" % (const[c], const[e]))
    print("  Permanencia: expansao %.3f (duracao media %.0f meses) | contracao %.3f (duracao media %.0f meses)" %
          (T[e, e], 1 / max(1 - T[e, e], 1e-9), T[c, c], 1 / max(1 - T[c, c], 1e-9)))
    em = (p_c > 0.5).astype(int)
    blocos, ini = [], None
    for m, v in em.items():
        if v and ini is None:
            ini = m
        if not v and ini is not None:
            blocos.append((ini, prev))
            ini = None
        prev = m
    if ini is not None:
        blocos.append((ini, prev))
    print("  Periodos classificados como contracao (prob. filtrada > 50%%): %s" %
          ("; ".join("%s a %s" % (s.strftime("%Y-%m"), f.strftime("%Y-%m")) for s, f in blocos) or "nenhum"))
    print("  Recessoes oficiais desde 2003: 2003-01 a 2003-06, 2008-10 a 2009-03, 2014-04 a 2016-11, 2020-01 a 2020-06 (conferir acima)")
    cur_m = curva_markov(pr[-1], T, c, e)
    print("  Mes mais recente: %s | prob. de estar em contracao: %.0f%%" % (y.index[-1].strftime("%Y-%m"), p_c.iloc[-1] * 100))

    print("  Validacao em tempo real (reestima ano a ano desde %d) ..." % args.desde)
    tr = markov_tempo_real(y, primeiro_ano=args.desde)
    tr_tv, cur_tv = None, None
    if getattr(args, "tvtp", False):
        try:
            Z = features_tvtp()
            print("\n  MARKOV COM TRANSICAO VARIAVEL (TVTP): variaveis %s, defasadas 1 mes" % list(Z.columns))
            cur_tv, par_tv, data_tv = curva_atual_tvtp(y, Z)
            print("  ajustado na amostra toda; ultimo mes usado: %s" % data_tv.strftime("%Y-%m"))
            print("  Parametros da transicao (positivo = aumenta a chance de ficar/entrar em contracao):")
            print(par_tv[[n for n in par_tv.index if "tvtp" in n.lower() or n.startswith("p[")]].round(3).to_string())
            print("  Validacao em tempo real do TVTP (reestima ano a ano desde 2012; pode demorar) ...")
            tr_tv = markov_tvtp_tempo_real(y, Z)
            if tr_tv is None or not len(tr_tv):
                print("  TVTP sem resultados na validacao (nao convergiu). Seguindo sem ele.")
                tr_tv = None
        except Exception as ex:  # noqa
            print("  TVTP nao rodou: %s" % str(ex)[:200])
            cur_tv, tr_tv = None, None

    # ---------------------------------------------------------- METODO 2
    curva_f, conv, g = pd.DataFrame(), None, None
    if "focus" in dados and len(qq):
        g = prepara_focus(dados["focus"])
        conv, tab_conv, (mae_qq, mae_yy) = detecta_convencao(g, qq, yy)
        real = qq if conv == "qq" else yy
        print("\n[2] FOCUS TRIMESTRAL (PIB Total)")
        print("  Pesquisas de %s a %s | horizontes cobertos (trimestres a frente): %s" % (
            g["mes"].min().strftime("%Y-%m"), g["mes"].max().strftime("%Y-%m"), sorted(g["h"].unique())))
        print("  Convencao: erro medio contra tri/tri anterior = %.2f p.p. | contra mesmo tri do ano anterior = %.2f p.p. -> usando '%s'" %
              (mae_qq, mae_yy, "tri contra tri anterior" if conv == "qq" else "contra mesmo tri do ano anterior"))
        print(tab_conv.round(2).to_string())
        if conv == "yy":
            print("  ATENCAO: o Focus trimestral mede a variacao contra o mesmo trimestre do ano anterior. O evento passa a ser 'PIB menor que um ano antes'.")
        g = focus_probabilidades(g, real)
        curva_f = curva_focus(g)
        ult = curva_f.dropna(how="all").index.max()
        print("  Ultima pesquisa usada: %s" % (ult.strftime("%Y-%m") if pd.notna(ult) else "n/d"))
        prox = g[(g["mes"] == g["mes"].max())].sort_values("Q")[["Q", "h", "Mediana", "p_neg"]]
        prox["p_neg"] = (prox["p_neg"] * 100).round(1)
        print("  Mediana e probabilidade de PIB negativo por trimestre (ultima pesquisa):")
        print(prox.to_string(index=False))
    else:
        print("\n[2] FOCUS TRIMESTRAL: sem dados na copia local (rode 'baixar').")

    # ---------------------------------------------------------- CURVA ATUAL
    atual = {}
    for H in HORIZ:
        atual[("Mudança de regime (atividade)", H)] = cur_m[H]
        if cur_tv is not None:
            atual[("Mudança de regime com indicadores antecedentes", H)] = cur_tv[H]
        vf = curva_f["M%d" % H].dropna().iloc[-1] if len(curva_f) and curva_f["M%d" % H].notna().any() else np.nan
        atual[("Focus (expectativas)", H)] = vf
        vfs = curva_f["H%d" % H].dropna().iloc[-1] if len(curva_f) and curva_f["H%d" % H].notna().any() else np.nan
        atual[("Focus (limite superior)", H)] = vfs
        vals = [v for v in (cur_m[H], vf) if not pd.isna(v)]
        atual[("Combinado", H)] = float(np.mean(vals)) if vals else np.nan
    nomes_cols = [n for n in ("Mudança de regime (atividade)", "Mudança de regime com indicadores antecedentes", "Focus (expectativas)", "Focus (limite superior)", "Combinado")
                  if any((n, H) in atual for H in HORIZ)]
    tab = pd.DataFrame({nome: [atual[(nome, H)] * 100 if not pd.isna(atual[(nome, H)]) else np.nan for H in HORIZ]
                        for nome in nomes_cols},
                       index=["%d m" % H for H in HORIZ]).round(1)
    print("\n[3] CURVA ATUAL (%% de chance de recessao no horizonte)")
    print("  Markov: a partir de %s (ultimo IBC-Br) | Focus: a partir da ultima pesquisa" % y.index[-1].strftime("%Y-%m"))
    print(tab.to_string())

    # ---------------------------------------------------------- VALIDACAO
    print("\n[4] VALIDACAO FORA DA AMOSTRA")
    print("  'todos os meses' inclui os meses em que ja ha recessao (o modelo so precisa dizer que ela continua).")
    print("  'inicio' avalia so os meses FORA de recessao: a pergunta e se a curva sobe ANTES de a recessao comecar (antecipacao).")
    linhas = []
    _, rot_p, conf_p, _ = data_contracoes(ibc)
    real_ev = yy if conv == "yy" else qq
    metodos_extra = {}
    if tr_tv is not None and len(tr_tv):
        metodos_extra["Markov-TVTP"] = tr_tv
    for H in HORIZ:
        meses = tr.index if len(tr) else pd.DatetimeIndex([])
        ev_c = evento_proprio(meses, rot_p, conf_p, H) if len(meses) else pd.Series(dtype=float)
        ev_o = evento_oficial(meses, rec, H) if len(meses) else pd.Series(dtype=float)
        ev_p = evento_pib(meses, real_ev, H) if len(meses) else pd.Series(dtype=float)
        fora_o = rec.reindex(meses).fillna(0) == 0
        fora_c = rot_p.reindex(meses).fillna(0) == 0
        fora_p = pd.Series([not (pd.Period(m, freq="Q") in real_ev.index and real_ev[pd.Period(m, freq="Q")] < 0) for m in meses], index=meses)
        sm = tr["H%d" % H] if len(tr) else pd.Series(dtype=float)
        sf = curva_f["M%d" % H].reindex(meses) if len(curva_f) else pd.Series(np.nan, index=meses)     # limite inferior do Focus
        sfi = curva_f["H%d" % H].reindex(meses) if len(curva_f) else pd.Series(np.nan, index=meses)    # limite superior (independencia)
        comb = pd.concat([sm, sf], axis=1).mean(axis=1)
        dist = meses_ate_inicio(meses, rec)
        sem3 = fora_o & ~(dist <= 3)
        series = [("Markov", sm), ("Focus (lim. inferior)", sf), ("Focus (lim. superior)", sfi), ("Combinado", comb)]
        for nome, tv_ in metodos_extra.items():
            st_ = tv_["H%d" % H].reindex(meses)
            series.append((nome, st_))
        for nome, s_ in series:
            linhas.append({"horizonte": "%d m" % H, "metodo": nome,
                           "AUC_todos_oficial": auc(ev_o, s_), "AUC_inicio_oficial": auc(ev_o[fora_o], s_[fora_o]),
                           "AUC_inicio_sem3m": auc(ev_o[sem3], s_[sem3]),
                           "AUC_inicio_propria": auc(ev_c[fora_c], s_[fora_c]), "AUC_inicio_PIB<0": auc(ev_p[fora_p], s_[fora_p]),
                           "Brier_PIB<0": brier(ev_p, s_), "meses_inicio": int((s_.notna() & fora_o).sum()),
                           "eventos_inicio_oficial": int(ev_o[fora_o].reindex(s_.dropna().index).sum())})
    val = pd.DataFrame(linhas)
    print(val.round(3).to_string(index=False))
    print("  Markov: parametros reestimados a cada ano so com dados passados (desde %d). Focus: erros so de trimestres ja divulgados." % args.desde)
    print("  'propria' = rotulo datado pelo comando 'rotulo' (vai ate %s). O Markov e esse rotulo usam o mesmo IBC-Br: comparacao favoravel a ele." % conf_p.strftime("%Y-%m"))
    if conv == "yy":
        print("  O Focus trimestral mede a variacao contra o mesmo trimestre do ano anterior: o evento 'PIB<0' e PIB MENOR QUE UM ANO ANTES (nao e recessao).")
    print("  AUC_inicio_sem3m: igual ao 'inicio', mas descartando os 3 meses imediatamente anteriores ao inicio da recessao (quando a atividade ja esta caindo).")
    print("  Se o AUC cair muito nessa coluna, o sinal vem do fim da fase anterior, nao de uma antecipacao de verdade. Vazio = horizonte de ate 3 meses (nao sobra mes positivo).")
    print("  Referencia: AUC 0,5 = acaso. Se o AUC de 'inicio' ficar perto de 0,5, a curva reflete persistencia (recessao ja em curso), nao antecipacao.")

    # ---------------------------------------------------------- ARQUIVOS
    a.SAIDA.mkdir(parents=True, exist_ok=True)
    carimbo = datetime.now().strftime("%Y-%m-%d_%H%M")
    arq = a.SAIDA / ("curva_recessao-%s.xlsx" % carimbo)
    hist_m = pd.DataFrame({"p_contracao_filtrada": p_c}).rename_axis("Data")
    for H in HORIZ:
        hist_m["H%d_amostra_toda" % H] = [curva_markov(pr[i], T, c, e)[H] for i in range(len(y))]
    with pd.ExcelWriter(arq) as w:
        tab.reset_index().rename(columns={"index": "horizonte"}).to_excel(w, sheet_name="curva_atual", index=False)
        val.to_excel(w, sheet_name="validacao", index=False)
        hist_m.reset_index().assign(Data=lambda x: pd.to_datetime(x["Data"]).dt.date).to_excel(w, sheet_name="markov_historico", index=False)
        if len(tr):
            tr.rename_axis("Data").reset_index().assign(Data=lambda x: pd.to_datetime(x["Data"]).dt.date).to_excel(w, sheet_name="markov_tempo_real", index=False)
        if len(curva_f):
            curva_f.rename_axis("Data").reset_index().assign(Data=lambda x: pd.to_datetime(x["Data"]).dt.date).to_excel(w, sheet_name="focus_curva", index=False)
        if g is not None:
            g.assign(Q=g["Q"].astype(str), qm=g["qm"].astype(str), mes=g["mes"].dt.date,
                     conhecido_em=pd.to_datetime(g["conhecido_em"]).dt.date).to_excel(w, sheet_name="focus_trimestres", index=False)
        pd.DataFrame({"Q": [str(q) for q in qq.index], "pib_tri_ant": qq.values}).to_excel(w, sheet_name="pib_ibge", index=False)
    png = a.SAIDA / ("fig_curva_recessao-%s.png" % carimbo)
    figura_curva(atual, png, "Probabilidade de Recessão por Horizonte")
    print("\nArquivos gerados:\n  ", arq, "\n  ", png)
    print("Pronto. Copie TODO este texto e cole na conversa.")


def main():
    ap = argparse.ArgumentParser(description="Curva de probabilidade de recessao (1 a 12 meses)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("diagnostico")
    sub.add_parser("baixar")
    sub.add_parser("rotulo")
    rr = sub.add_parser("rodar")
    rr.add_argument("--desde", type=int, default=2010, help="primeiro ano da validacao em tempo real do Markov (2008 inclui a recessao de 2008, com so 4 anos de treino)")
    rr.add_argument("--tvtp", action="store_true", help="inclui o Markov com probabilidade de transicao variavel (VIX, EWZ e dolar)")
    args = ap.parse_args()
    try:
        {"diagnostico": cmd_diagnostico, "baixar": cmd_baixar, "rotulo": cmd_rotulo, "rodar": cmd_rodar}[args.cmd](args)
    except RuntimeError as e:
        print("\nPAROU:", e)
        sys.exit(1)


if __name__ == "__main__":
    main()
