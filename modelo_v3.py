# -*- coding: utf-8 -*-
"""
modelo_v3.py - Versao 3 do Risco Sistemico Brasil
  * alvo ANTECIPADO: "recessao agora ou nos proximos H meses" (H = 6 e 12)
  * variaveis ANTECEDENTES (VIX, curva dos EUA, dolar, Ibovespa, juros reais, Focus) alem das 58 variaveis macro
  * variavel descontinuada (SGS 23063) RETIRADA do modelo
  * validacao FORA DA AMOSTRA: (a) leave-one-episode-out e (b) walk-forward com refit anual
  * calibracao dos PESOS dos componentes com validacao aninhada
  * calibracao das probabilidades (Platt) para o semaforo 50% / 55%

Usa o atualiza_risco.py e o testes_decisoes.py que ja estao na mesma pasta (src\\models). Usa as copias locais
em atualizacao\\cache. So os comandos "baixar" acessam a internet. Nao grava nada fora de atualizacao\\ e pickle\\v3\\.

Comandos (da pasta raiz do projeto, ambiente .venv311):
  .venv311\\Scripts\\python.exe src\\models\\modelo_v3.py baixar                 (tudo)
  .venv311\\Scripts\\python.exe src\\models\\modelo_v3.py baixar --so-focus      (so o Focus; mantem o resto)
  .venv311\\Scripts\\python.exe src\\models\\modelo_v3.py importar-focus         (Focus a partir de CSVs baixados no navegador)
  .venv311\\Scripts\\python.exe src\\models\\modelo_v3.py diagnostico-focus      (testa a rede ate o servidor do Focus)
  .venv311\\Scripts\\python.exe src\\models\\modelo_v3.py validar
  .venv311\\Scripts\\python.exe src\\models\\modelo_v3.py rodar --horizonte 12

LIMITES QUE NAO DA PARA CONTORNAR (leia o resultado com eles em mente):
  - O rotulo de recessao termina em fev/2025: com alvo de H meses, so da para avaliar ate (fev/2025 - H).
    Os meses depois disso sao PREVISAO sem verificacao.
  - Ha so 4 episodios de recessao (2003, 2008-09, 2014-16, 2020). Qualquer conclusao tem pouca forca estatistica.
  - O rotulo nao foi estendido: nao ha comunicado do CODACE sobre recessao depois de 2020.
  - Variaveis macro do Banco Central sao defasadas 2 meses no modelo (publicam com atraso); se isso nao for feito,
    o teste enxerga o futuro. (opcao --lag-macro)
"""
import argparse
import pickle
import sys
import time
import warnings
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import atualiza_risco as a  # noqa: E402
import testes_decisoes as td  # noqa: E402

CACHE_ANT = a.CACHE / "antecedentes.pkl"
PESOS_DOC = (0.393, 0.425, 0.182)   # modelo, turbulencia, absorcao
LAG_MACRO = 2
FAIXA_ATENCAO, FAIXA_ALTA = 50, 55
YAHOO_ANT = {"VIX": "^VIX", "UST10": "^TNX", "DXY": "DX-Y.NYB", "USDBRL": "BRL=X", "EWZ": "EWZ", "BRENT": "BZ=F"}
FOCUS_IND = {"IPCA": "ipca", "PIB Total": "pib", "Selic": "selic", "Câmbio": "cambio"}
SGS_SELIC_META = 432
OLINDA_HOST = "olinda.bcb.gov.br"
OLINDA = "https://olinda.bcb.gov.br/olinda/servico/Expectativas/versao/v1/odata/ExpectativasMercadoAnuais"
FOCUS_DIR = a.RAIZ / "atualizacao" / "focus_manual"


# ============================================================================
# 1) DOWNLOAD DAS VARIAVEIS ANTECEDENTES
# ============================================================================
def baixa_yahoo(ticker):
    import yfinance as yf
    for t in range(3):
        try:
            d = yf.download(ticker, start="2002-01-01", interval="1mo", progress=False, auto_adjust=True)
            c = d["Close"]
            if isinstance(c, pd.DataFrame):
                c = c.iloc[:, 0]
            c = c.dropna()
            c.index = pd.to_datetime(c.index).tz_localize(None).to_period("M").to_timestamp()
            c = c[~c.index.duplicated(keep="last")]
            c = c[c.index < a.hoje_mes()]
            if len(c) > 24:
                return c.astype(float)
        except Exception:  # noqa
            pass
        time.sleep(2 * (t + 1))
    return None


def baixa_sgs_diaria(codigo):
    """Serie diaria do SGS em janelas de ate 9 anos (o BC limita a 10) -> ultimo valor de cada mes."""
    from bcb import sgs
    partes, ini, fim_total = [], pd.Timestamp("2002-01-01"), pd.Timestamp.today()
    while ini <= fim_total:
        fim = min(ini + pd.DateOffset(years=9), fim_total)
        ok, ult = False, None
        for t in range(3):
            try:
                x = sgs.get({"v": codigo}, start=ini.strftime("%Y-%m-%d"), end=fim.strftime("%Y-%m-%d"))
                if x is not None and len(x):
                    partes.append(x["v"])
                ok = True
                break
            except Exception as e:  # noqa
                ult = e
                time.sleep(2 * (t + 1))
        if not ok:
            raise RuntimeError("SGS %s falhou: %s" % (codigo, str(ult)[:100]))
        ini = fim + pd.Timedelta(days=1)
    if not partes:
        raise RuntimeError("SGS %s sem dados" % codigo)
    s = pd.concat(partes)
    s = s[~s.index.duplicated(keep="last")]
    m = a.mensal(s)
    return m[m.index < a.hoje_mes()].astype(float)


def _url_olinda(filtro, topo, skip, var=1):
    """Monta a URL a mao. Espacos viram %20 (o requests os trocaria por '+', que o servidor do BC le como soma).
    var=1 mantem o apostrofo; var=2 codifica tudo (%27)."""
    from urllib.parse import quote
    f = quote(filtro, safe="'" if var == 1 else "")
    return "%s?$top=%d&$skip=%d&$format=json&$filter=%s" % (OLINDA, topo, skip, f)


def _olinda(filtro, topo, skip, var=1, tentativas=3):
    """Uma chamada ao OData. Devolve (DataFrame | None, mensagem de erro com o corpo da resposta do servidor)."""
    import requests
    ult = ""
    for t in range(tentativas):
        try:
            r = requests.get(_url_olinda(filtro, topo, skip, var), timeout=120)
            if r.status_code >= 400:
                ult = "HTTP %d: %s" % (r.status_code, r.text[:300].replace("\n", " "))
                if r.status_code == 400:
                    return None, ult          # consulta recusada: repetir igual nao adianta
                time.sleep(3 * (t + 1))
                continue
            return pd.DataFrame(r.json().get("value", [])), ""
        except Exception as e:  # noqa
            ult = str(e)[:200]
            if "getaddrinfo" in ult or "NameResolution" in ult:
                break
            time.sleep(3 * (t + 1))
    return None, ult


def _focus_paginado(ind, topo, var=1):
    partes, skip = [], 0
    while True:
        df, erro = _olinda("Indicador eq '%s'" % ind, topo, skip, var)
        if df is None:
            return None, erro
        if len(df) == 0:
            break
        partes.append(df)
        if len(df) < topo:
            break
        skip += topo
        if skip > 800000:
            break
    if not partes:
        return None, "resposta vazia"
    return pd.concat(partes), ""


def _focus_por_ano(ind, var=1):
    partes, erros = [], []
    for ano in range(2002, pd.Timestamp.today().year + 2):
        df, erro = _olinda("Indicador eq '%s' and DataReferencia eq '%d'" % (ind, ano), 100000, 0, var)
        if df is None:
            erros.append("%d: %s" % (ano, erro))
            continue
        if len(df):
            partes.append(df)
    if not partes:
        return None, "; ".join(erros[:2])
    return pd.concat(partes), ""


def _focus_bcb(ind):
    """Plano reserva: usa a propria biblioteca python-bcb (ela monta a URL do jeito que o servidor aceita)."""
    try:
        from bcb import Expectativas
        ep = Expectativas().get_endpoint("ExpectativasMercadoAnuais")
        df = ep.query().filter(ep.Indicador == ind).limit(1000000).collect()
        if df is None or len(df) == 0:
            return None, "python-bcb devolveu tabela vazia"
        return df, ""
    except Exception as e:  # noqa
        return None, "python-bcb: %s" % str(e)[:200]


def baixa_focus():
    """Medianas anuais do Focus. Para cada indicador tenta, na ordem: URL com %20 paginada, URL com %27 paginada,
    uma consulta por ano de referencia e, por fim, a biblioteca python-bcb. Mostra o motivo exato de cada recusa."""
    partes = []
    estrategias = (("URL com %20, paginado 10 mil", lambda i: _focus_paginado(i, 10000, 1)),
                   ("URL com %20 e %27, paginado 10 mil", lambda i: _focus_paginado(i, 10000, 2)),
                   ("por ano de referencia", lambda i: _focus_por_ano(i, 1)),
                   ("python-bcb", _focus_bcb))
    for ind in FOCUS_IND:
        df, erros = None, []
        for nome, fn in estrategias:
            df, erro = fn(ind)
            if df is not None:
                print("   Focus %-10s: %7d linhas (%s)" % (ind, len(df), nome))
                break
            erros.append("[%s] %s" % (nome, erro))
            print("   Focus %-10s: '%s' recusada -> %s" % (ind, nome, erro[:200]))
        if df is None:
            raise RuntimeError("Focus '%s' falhou em todas as estrategias. %s" % (ind, " | ".join(erros)[:700]))
        partes.append(df)
    return pd.concat(partes)


def le_focus_csv():
    """Le CSVs baixados no navegador (pasta atualizacao\\focus_manual). Aceita separador , ou ; e decimal , ou ."""
    arqs = sorted(FOCUS_DIR.glob("*.csv"))
    if not arqs:
        raise RuntimeError("Nao achei nenhum .csv em %s" % FOCUS_DIR)
    partes = []
    for f in arqs:
        df = pd.read_csv(f, sep=None, engine="python", dtype=str, encoding="utf-8-sig")
        df.columns = [c.strip().strip('"') for c in df.columns]
        falta = [c for c in ("Indicador", "Data", "DataReferencia", "Mediana") if c not in df.columns]
        if falta:
            raise RuntimeError("%s: faltam as colunas %s (colunas encontradas: %s)" % (f.name, falta, list(df.columns)))
        df["Mediana"] = pd.to_numeric(df["Mediana"].str.replace(",", ".", regex=False), errors="coerce")
        if "baseCalculo" not in df.columns:
            df["baseCalculo"] = "0"
        partes.append(df)
        print("   %-40s %7d linhas | indicadores: %s" % (f.name, len(df), ", ".join(sorted(df["Indicador"].dropna().unique()))))
    return pd.concat(partes)


def focus_mensal(df):
    """Mediana da ultima pesquisa do mes, para o ano corrente (_0) e o seguinte (_1). Usa so baseCalculo = 0."""
    df = df.copy()
    if "baseCalculo" in df.columns:
        df = df[pd.to_numeric(df["baseCalculo"], errors="coerce") == 0]
    df["Mediana"] = pd.to_numeric(df["Mediana"], errors="coerce")
    df["Data"] = pd.to_datetime(df["Data"], errors="coerce")
    df = df[df["Data"] >= "2002-01-01"]
    df["ref"] = pd.to_numeric(df["DataReferencia"], errors="coerce")
    df["off"] = df["ref"] - df["Data"].dt.year
    df["mes"] = df["Data"].dt.to_period("M").dt.to_timestamp()
    df = df[df["off"].isin([0, 1])].sort_values("Data")
    out = {}
    for ind, nome in FOCUS_IND.items():
        for off in (0, 1):
            x = df[(df["Indicador"] == ind) & (df["off"] == off)]
            if len(x):
                s = x.groupby("mes")["Mediana"].last().astype(float)
                out["focus_%s_%d" % (nome, off)] = s[s.index < a.hoje_mes()]
    return out


def carrega_ant():
    if not CACHE_ANT.exists():
        raise RuntimeError("Nao achei %s. Rode antes:  modelo_v3.py baixar" % CACHE_ANT.name)
    with open(CACHE_ANT, "rb") as f:
        return pickle.load(f)


def grava_focus(df, origem):
    ant = {}
    if CACHE_ANT.exists():
        with open(CACHE_ANT, "rb") as f:
            ant = pickle.load(f)
    fm = focus_mensal(df)
    if not fm:
        raise RuntimeError("Nao consegui montar nenhuma serie do Focus (conferir indicadores e datas do arquivo).")
    for k, v in fm.items():
        ant[k] = v
    a.CACHE.mkdir(parents=True, exist_ok=True)
    with open(CACHE_ANT, "wb") as f:
        pickle.dump(ant, f)
    t = pd.DataFrame([(k, origem, v.index.min().strftime("%Y-%m"), v.index.max().strftime("%Y-%m"), len(v)) for k, v in fm.items()],
                     columns=["variavel", "fonte", "inicio", "ultimo", "meses"])
    pd.set_option("display.width", 250)
    print("\n" + t.to_string(index=False))
    print("\nCopia local salva em:", CACHE_ANT)


def cmd_importar_focus(args):
    print("Lendo CSVs do Focus em", FOCUS_DIR)
    grava_focus(le_focus_csv(), "Focus (CSV manual)")
    print("Pronto. Copie TODO este texto e cole na conversa.")


def cmd_diagnostico_focus(args):
    import socket
    import requests
    print("DIAGNOSTICO DE REDE - Focus (somente consulta, nada e gravado)")
    for host in ("api.bcb.gov.br", "www3.bcb.gov.br", OLINDA_HOST, "query1.finance.yahoo.com"):
        try:
            ip = socket.gethostbyname(host)
            print("  DNS  %-28s OK  (%s)" % (host, ip))
        except Exception as e:  # noqa
            print("  DNS  %-28s FALHOU (%s)" % (host, str(e)[:60]))
    try:
        r = requests.get(OLINDA, params={"$top": "1", "$format": "json"}, timeout=60)
        print("  HTTP %s -> status %s | %d bytes | %s" % (OLINDA_HOST, r.status_code, len(r.content), r.text[:120].replace("\n", " ")))
    except Exception as e:  # noqa
        print("  HTTP %s FALHOU: %s" % (OLINDA_HOST, str(e)[:160]))
    for var in (1, 2):
        url = _url_olinda("Indicador eq 'IPCA'", 2, 0, var)
        try:
            r = requests.get(url, timeout=60)
            print("  Consulta com filtro (variante %d) -> status %s | %s" % (var, r.status_code, r.text[:160].replace("\n", " ")))
        except Exception as e:  # noqa
            print("  Consulta com filtro (variante %d) FALHOU: %s" % (var, str(e)[:120]))
    print("  URL testada (variante 1):", _url_olinda("Indicador eq 'IPCA'", 2, 0, 1))
    import os
    prox = {k: v for k, v in os.environ.items() if k.lower() in ("http_proxy", "https_proxy", "no_proxy")}
    print("  Variaveis de proxy no ambiente:", prox if prox else "nenhuma")
    print("Leitura: se o DNS de olinda.bcb.gov.br falha e o de api.bcb.gov.br funciona, o bloqueio e so desse nome de servidor"
          " (rede da empresa). Se o navegador abre o endereco, use 'importar-focus'; se nao abre, peca liberacao ao TI.")
    print("Pronto. Copie TODO este texto e cole na conversa.")


def cmd_baixar(args):
    a.CACHE.mkdir(parents=True, exist_ok=True)
    ant = {}
    if CACHE_ANT.exists():
        with open(CACHE_ANT, "rb") as f:
            ant = pickle.load(f)
    st = []

    def reg(nome, fonte, s, erro=None):
        if s is not None and len(s):
            st.append((nome, fonte, "baixada agora", s.index.min().strftime("%Y-%m"), s.index.max().strftime("%Y-%m"), len(s)))
        else:
            vel = ant.get(nome)
            st.append((nome, fonte, "FALHOU (%s)%s" % (str(erro)[:60], " - mantida copia antiga" if vel is not None else ""),
                       "", "" if vel is None else vel.index.max().strftime("%Y-%m"), 0 if vel is None else len(vel)))

    print("Baixando variaveis antecedentes (pode levar alguns minutos)...")
    if not args.so_focus:
        for nome, tk in YAHOO_ANT.items():
            s = baixa_yahoo(tk)
            if s is not None:
                ant[nome] = s
            reg(nome, "Yahoo " + tk, s, "sem dados")
        try:
            s = baixa_sgs_diaria(SGS_SELIC_META)
            ant["SELIC_META"] = s
            reg("SELIC_META", "SGS %d" % SGS_SELIC_META, s)
        except Exception as e:  # noqa
            reg("SELIC_META", "SGS %d" % SGS_SELIC_META, None, e)
    try:
        fm = focus_mensal(baixa_focus())
        for k, v in fm.items():
            ant[k] = v
            reg(k, "Focus (Olinda)", v)
    except Exception as e:  # noqa
        reg("FOCUS", "Focus (Olinda)", None, e)
    with open(CACHE_ANT, "wb") as f:
        pickle.dump(ant, f)
    t = pd.DataFrame(st, columns=["variavel", "fonte", "status", "inicio", "ultimo", "meses"])
    pd.set_option("display.width", 250)
    pd.set_option("display.max_colwidth", 90)
    print("\n" + t.to_string(index=False))
    print("\nCopia local salva em:", CACHE_ANT)
    print("Observacao: o EMBI+ (risco-pais, SGS 40940) esta inativo desde 30/07/2024 e NAO foi usado.")
    print("Pronto. Copie TODO este texto e cole na conversa.")


# ============================================================================
# 2) FEATURES, ALVO, FOLDS
# ============================================================================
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


def le_rec():
    r = pd.read_excel(a.RAW / "recessao_br.xlsx")
    col = [c for c in r.columns if c != "Data"][0]
    r["Data"] = pd.to_datetime(r["Data"])
    y = r.set_index("Data")[col].sort_index()
    return y[~y.index.duplicated(keep="last")].astype(int)


def alvo(rec, idx, h):
    r = rec.reindex(idx).astype(float)
    return r[::-1].rolling(h + 1, min_periods=h + 1).max()[::-1].rename("y")


def feats_ant(ant, mercado, bcb, idx):
    F = {}
    bv, sp, irx = mercado["^BVSP"], mercado["^GSPC"], mercado["^IRX"]
    F["ibov_ret6"] = np.log(bv / bv.shift(6))
    F["ibov_dd12"] = bv / bv.rolling(12).max() - 1
    F["spx_ret6"] = np.log(sp / sp.shift(6))
    F["irx_eua"] = irx
    if "UST10" in ant:
        ix = irx.index.union(ant["UST10"].index)
        F["ust_inclinacao"] = ant["UST10"].reindex(ix) - irx.reindex(ix)
    if "VIX" in ant:
        F["vix"] = ant["VIX"]
        F["vix_chg3"] = ant["VIX"] - ant["VIX"].shift(3)
    if "DXY" in ant:
        F["dxy_ret6"] = np.log(ant["DXY"] / ant["DXY"].shift(6))
    if "USDBRL" in ant:
        F["brl_ret6"] = np.log(ant["USDBRL"] / ant["USDBRL"].shift(6))
        F["brl_vol6"] = np.log(ant["USDBRL"] / ant["USDBRL"].shift(1)).rolling(6).std()
    if "EWZ" in ant:
        F["ewz_ret6"] = np.log(ant["EWZ"] / ant["EWZ"].shift(6))
    if "BRENT" in ant:
        F["brent_ret6"] = np.log(ant["BRENT"] / ant["BRENT"].shift(6))
    if "SELIC_META" in ant:
        sm = ant["SELIC_META"]
        F["selic_meta"] = sm
        F["selic_chg6"] = sm - sm.shift(6)
        if 433 in bcb:
            ipca = bcb[433].dropna()
            ipca12 = (np.exp(np.log1p(ipca / 100).rolling(12).sum()) - 1) * 100
            F["juro_real"] = sm - ipca12.shift(1).reindex(sm.index)
    for k, v in ant.items():
        if k.startswith("focus_"):
            F[k] = v
    if "focus_pib_0" in ant:
        F["focus_pib0_rev3"] = ant["focus_pib_0"] - ant["focus_pib_0"].shift(3)
    if "focus_selic_1" in ant and "SELIC_META" in ant:
        F["focus_inclinacao_selic"] = ant["focus_selic_1"] - ant["SELIC_META"].reindex(ant["focus_selic_1"].index)
    df = pd.DataFrame({k: v for k, v in F.items()}).reindex(idx)
    return df.replace([np.inf, -np.inf], np.nan)


def monta_base(lag_macro, sem_focus=False):
    a.SERIES_ACESSORIO["Imovel"] = 21340
    bcb, _ = a.carrega_bcb(forcar=False)
    yahoo, _ = a.carrega_yahoo(forcar=False)
    d = a.prepara(bcb, yahoo, congelar=[a.COL_EMPRESTIMOS])
    ant = carrega_ant()
    X = d["X"]
    idx = X.index
    macro = X.drop(columns=[c for c in ("Adj Close", a.COL_EMPRESTIMOS) if c in X.columns])
    leg_niv = macro.shift(lag_macro)
    leg_var = pd.DataFrame(index=macro.index)
    for c in macro.columns:
        s = macro[c]
        leg_var[c] = np.log(s).diff(12) if (s > 0).all() else s.diff(12)
    leg_var = leg_var.replace([np.inf, -np.inf], np.nan).shift(lag_macro)
    mercado = a.monta_mercado(yahoo)
    antf = feats_ant(ant, mercado, bcb, idx)
    if sem_focus:
        antf = antf.drop(columns=[c for c in antf.columns if c.startswith("focus_")])
    h = td.historico(d)
    tsas = pd.DataFrame({"turb_esc": h["ts"], "abs_esc": h["as_max_jan15"]}).reindex(idx)
    return {"d": d, "idx": idx, "leg_niv": leg_niv, "leg_var": leg_var, "ant": antf, "tsas": tsas,
            "ts_ini": h.index.min(), "p_leg": d["prob"].reindex(idx), "lag_macro": lag_macro, "sem_focus": sem_focus}


MODELOS = {
    "M1 RF legado (niveis)":                  (["leg_niv"], "rf", False),
    "M2 RF legado (variacao 12m)":            (["leg_var"], "rf", False),
    "M3 Logit antecedentes":                  (["ant"], "lr", False),
    "M4 RF antecedentes":                     (["ant"], "rf", False),
    "M5 RF antecedentes + legado (var 12m)":  (["ant", "leg_var"], "rf", False),
    "M6 Logit antecedentes + Turb + Abs":     (["ant", "tsas"], "lr", True),
}


def frame(base, grupos):
    return pd.concat([base[g] for g in grupos], axis=1)


def build(est):
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    if est == "rf":
        return Pipeline([("imp", SimpleImputer(strategy="median")),
                         ("m", RandomForestClassifier(n_estimators=300, max_depth=4, min_samples_leaf=5,
                                                      class_weight="balanced_subsample", random_state=42, n_jobs=1))])
    return Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler()),
                     ("m", LogisticRegression(C=0.1, class_weight="balanced", max_iter=3000))])


def faz_folds(rec, idx_ok):
    ep = blocos(rec.dropna())
    mids = []
    for (s0, e0), (s1, e1) in zip(ep[:-1], ep[1:]):
        n = (s1.year - e0.year) * 12 + s1.month - e0.month
        mids.append(e0 + pd.DateOffset(months=n // 2))
    bounds = [idx_ok.min()] + mids + [idx_ok.max() + pd.DateOffset(months=1)]
    folds = []
    for i in range(len(bounds) - 1):
        a0, b0 = bounds[i], bounds[i + 1] - pd.DateOffset(months=1)
        nome = "?"
        for s0, e0 in ep:
            if a0 <= s0 <= b0:
                nome = str(s0.year)
        folds.append((a0, b0, nome))
    return folds


def oos_loeo(F, y, h, folds, est, valid):
    pred = pd.Series(np.nan, index=F.index)
    ok = y.notna() & valid
    for a0, b0, _ in folds:
        te = ok & (F.index >= a0) & (F.index <= b0)
        tr = ok & ~((F.index >= a0 - pd.DateOffset(months=h)) & (F.index <= b0 + pd.DateOffset(months=h)))
        if te.sum() == 0 or y[tr].nunique() < 2 or y[tr].sum() < 8:
            continue
        m = build(est).fit(F[tr], y[tr].astype(int))
        pred[te] = m.predict_proba(F[te])[:, 1]
    return pred


def oos_wf(F, y, h, est, valid, primeiro_ano=2012):
    pred = pd.Series(np.nan, index=F.index)
    ok = y.notna() & valid
    for Y in sorted(set(F.index[ok].year)):
        if Y < primeiro_ano:
            continue
        te = ok & (F.index.year == Y)
        tr = ok & (F.index <= pd.Timestamp(Y, 1, 1) - pd.DateOffset(months=h + 1))
        if te.sum() == 0 or y[tr].nunique() < 2 or y[tr].sum() < 8:
            continue
        m = build(est).fit(F[tr], y[tr].astype(int))
        pred[te] = m.predict_proba(F[te])[:, 1]
    return pred


def auc(y, s):
    from sklearn.metrics import roc_auc_score
    z = pd.concat([y, s], axis=1).dropna()
    if len(z) < 12 or z.iloc[:, 0].nunique() < 2:
        return np.nan
    return float(roc_auc_score(z.iloc[:, 0], z.iloc[:, 1]))


class Cal:
    """Calibracao de Platt: transforma um escore em probabilidade de 'recessao agora ou nos proximos H meses'."""
    def __init__(self, x, y):
        from sklearn.linear_model import LogisticRegression
        z = pd.concat([x, y], axis=1).dropna()
        if z.iloc[:, 1].nunique() < 2:
            raise RuntimeError("Calibracao impossivel: so ha uma classe nos dados fora da amostra.")
        self.lr = LogisticRegression(C=1e4, max_iter=2000).fit(z.iloc[:, [0]].values, z.iloc[:, 1].astype(int).values)

    def __call__(self, x):
        x = pd.Series(x)
        out = pd.Series(np.nan, index=x.index)
        ok = x.notna()
        if ok.any():
            out[ok] = self.lr.predict_proba(x[ok].values.reshape(-1, 1))[:, 1]
        return out


def antecipacao(pred, y, rec, h):
    m = pred.notna() & y.notna()
    if (m & (y == 0)).sum() < 12:
        return {}, np.nan
    thr = pred[m & (y == 0)].quantile(0.90)
    res = {}
    for s0, e0 in blocos(rec.dropna()):
        w = pred.loc[s0 - pd.DateOffset(months=h): s0].dropna()
        if len(w) == 0:
            res[str(s0.year)] = "n/d"
            continue
        al = w[w >= thr]
        if len(al) == 0:
            res[str(s0.year)] = "nao captou"
        else:
            lead = (s0.year - al.index.min().year) * 12 + s0.month - al.index.min().month
            res[str(s0.year)] = "%+dm" % lead if lead != 0 else "0m"
    return res, float(thr)


def grade_pesos(comp, doc=PESOS_DOC, tol=0.005):
    """Melhor combinacao (p, turbulencia, absorcao) em grade de 0,1. Em empate (<= tol), escolhe a mais proxima da do documento."""
    linhas = []
    for w1 in np.arange(0, 1.0001, 0.1):
        for w2 in np.arange(0, 1.0001 - w1, 0.1):
            w3 = max(0.0, 1 - w1 - w2)
            s = w1 * comp["p"] + w2 * comp["ts"] + w3 * comp["ab"]
            linhas.append((round(w1, 1), round(w2, 1), round(w3, 1), auc(comp["y"], s)))
    g = pd.DataFrame(linhas, columns=["w_modelo", "w_turb", "w_abs", "auc"]).dropna()
    if g.empty:
        return None, g
    mx = g["auc"].max()
    cand = g[g["auc"] >= mx - tol].copy()
    cand["dist"] = np.sqrt((cand["w_modelo"] - doc[0]) ** 2 + (cand["w_turb"] - doc[1]) ** 2 + (cand["w_abs"] - doc[2]) ** 2)
    best = cand.sort_values(["dist", "auc"], ascending=[True, False]).iloc[0]
    return (float(best["w_modelo"]), float(best["w_turb"]), float(best["w_abs"])), g.sort_values("auc", ascending=False)


# ============================================================================
# 3) AVALIACAO POR HORIZONTE
# ============================================================================
def avalia(base, rec, h, so_modelo=None):
    idx = base["idx"]
    y = alvo(rec, idx, h)
    comum = pd.Series(idx >= base["ts_ini"], index=idx)
    folds = faz_folds(rec, y.index[y.notna()])
    out = {"h": h, "y": y, "folds": folds, "comum": comum, "preds": {}}
    linhas, leads = [], []
    for nome, (grupos, est, usa_tsas) in MODELOS.items():
        if so_modelo and not nome.startswith(so_modelo):
            continue
        F = frame(base, grupos)
        valid = (F.notna().mean(axis=1) >= 0.5)
        p_l = oos_loeo(F, y, h, folds, est, valid)
        p_w = oos_wf(F, y, h, est, valid)
        out["preds"][nome] = {"loeo": p_l, "wf": p_w, "F": F, "valid": valid, "est": est, "usa_tsas": usa_tsas}
        r = {"modelo": nome, "n_var": F.shape[1], "AUC_loeo": auc(y[comum], p_l[comum]), "AUC_walkforward": auc(y[comum], p_w[comum])}
        for a0, b0, fn in folds:
            mk = comum & (idx >= a0) & (idx <= b0)
            r["AUC_fold_" + fn] = auc(y[mk], p_l[mk])
        linhas.append(r)
        lead, thr = antecipacao(p_l, y, rec, h)
        leads.append({"modelo": nome, "limiar_FP10%": thr, **lead})
    # referencias sem treino (nao tem fora da amostra: nao ha ajuste ao rotulo)
    ts, ab, p_leg = base["tsas"]["turb_esc"], base["tsas"]["abs_esc"], base["p_leg"]
    v2 = PESOS_DOC[0] * p_leg + PESOS_DOC[1] * ts + PESOS_DOC[2] * ab
    refs = {"R1 Turbulencia (sem treino)": ts, "R2 Absorcao corrigida (sem treino)": ab,
            "R3 Escore v2 (modelo legado dentro da amostra)": v2}
    for nome, s in refs.items():
        linhas.append({"modelo": nome, "n_var": np.nan, "AUC_loeo": auc(y[comum], s[comum]), "AUC_walkforward": np.nan})
        lead, thr = antecipacao(s.where(comum), y, rec, h)
        leads.append({"modelo": nome, "limiar_FP10%": thr, **lead})
    out["resumo"] = pd.DataFrame(linhas)
    out["leads"] = pd.DataFrame(leads)
    out["refs"] = refs
    cand = out["resumo"][out["resumo"]["modelo"].map(lambda n: n in MODELOS and not MODELOS[n][2])].copy()
    cand["media"] = cand[["AUC_loeo", "AUC_walkforward"]].mean(axis=1)
    out["melhor"] = cand.sort_values("media", ascending=False).iloc[0]["modelo"] if len(cand) and cand["media"].notna().any() else None
    return out


def pesos_e_cal(base, rec, ev, melhor):
    """Calibra probabilidade do modelo, pesos dos componentes (com validacao aninhada) e a probabilidade final."""
    y, folds, comum, idx = ev["y"], ev["folds"], ev["comum"], base["idx"]
    p_oos = ev["preds"][melhor]["loeo"]
    cal1 = Cal(p_oos[comum], y[comum])
    comp = pd.DataFrame({"p": cal1(p_oos), "ts": base["tsas"]["turb_esc"], "ab": base["tsas"]["abs_esc"], "y": y})
    comp = comp[comum & comp["p"].notna() & comp["ts"].notna() & comp["ab"].notna() & comp["y"].notna()].copy()
    comp["fold"] = ""
    for a0, b0, fn in folds:
        comp.loc[(comp.index >= a0) & (comp.index <= b0), "fold"] = fn
    pesos, grade = grade_pesos(comp)
    doc = PESOS_DOC[0] * comp["p"] + PESOS_DOC[1] * comp["ts"] + PESOS_DOC[2] * comp["ab"]
    iguais = (comp["p"] + comp["ts"] + comp["ab"]) / 3
    aninhado = pd.Series(np.nan, index=comp.index)
    pesos_fold, auc_fold = [], {"So o modelo": [], "Pesos do documento": [], "Pesos iguais": [], "Pesos calibrados (aninhado)": []}
    for fn in sorted(set(comp["fold"])):
        tr, te = comp[comp["fold"] != fn], comp[comp["fold"] == fn]
        if len(te) == 0 or tr["y"].nunique() < 2 or te["y"].nunique() < 2:
            continue
        w, _ = grade_pesos(tr)    # pesos escolhidos SO com os outros episodios
        if w is None:
            continue
        sc = w[0] * te["p"] + w[1] * te["ts"] + w[2] * te["ab"]
        aninhado[te.index] = sc
        pesos_fold.append((fn, w[0], w[1], w[2]))
        auc_fold["So o modelo"].append(auc(te["y"], te["p"]))
        auc_fold["Pesos do documento"].append(auc(te["y"], doc[te.index]))
        auc_fold["Pesos iguais"].append(auc(te["y"], iguais[te.index]))
        auc_fold["Pesos calibrados (aninhado)"].append(auc(te["y"], sc))
    cmp = pd.DataFrame([
        ("So o modelo", auc(comp["y"], comp["p"]), np.nanmean(auc_fold["So o modelo"]) if auc_fold["So o modelo"] else np.nan),
        ("Pesos do documento (39,3/42,5/18,2)", auc(comp["y"], doc), np.nanmean(auc_fold["Pesos do documento"]) if auc_fold["Pesos do documento"] else np.nan),
        ("Pesos iguais (1/3 cada)", auc(comp["y"], iguais), np.nanmean(auc_fold["Pesos iguais"]) if auc_fold["Pesos iguais"] else np.nan),
        ("Pesos calibrados, SEM validacao (otimista)", auc(comp["y"], pesos[0] * comp["p"] + pesos[1] * comp["ts"] + pesos[2] * comp["ab"]) if pesos else np.nan, np.nan),
        ("Pesos calibrados, COM validacao aninhada", auc(comp["y"], aninhado), np.nanmean(auc_fold["Pesos calibrados (aninhado)"]) if auc_fold["Pesos calibrados (aninhado)"] else np.nan),
    ], columns=["combinacao", "AUC_junto", "AUC_media_por_episodio"])
    cmp.attrs["pesos_por_episodio"] = pesos_fold
    comb_oos = pd.Series(np.nan, index=idx)
    w_use = pesos if pesos else PESOS_DOC
    comb_oos[comp.index] = w_use[0] * comp["p"] + w_use[1] * comp["ts"] + w_use[2] * comp["ab"]
    cal2 = Cal(comb_oos, y)
    return {"cal1": cal1, "cal2": cal2, "pesos": pesos, "grade": grade, "comparacao": cmp, "comp": comp, "comb_oos": comb_oos}


def tabela_limiares(prob, y, comum):
    m = prob.notna() & y.notna() & comum
    r = []
    for lim in (30, 40, 45, 50, 55, 60, 65, 70):
        al = (prob[m] * 100) >= lim
        sens = float(al[y[m] == 1].mean() * 100) if (y[m] == 1).any() else np.nan
        fa = float(al[y[m] == 0].mean() * 100) if (y[m] == 0).any() else np.nan
        r.append({"limite_%": lim, "sensibilidade_%": round(sens, 1), "alarme_falso_%": round(fa, 1)})
    return pd.DataFrame(r)


# ============================================================================
# 4) COMANDOS
# ============================================================================
def cabecalho(base, rec):
    ult_rot = rec.index.max()
    print("Ultimo mes do rotulo de recessao: %s | meses de recessao: %d | episodios: %s" %
          (ult_rot.strftime("%Y-%m"), int(rec.sum()), ", ".join("%s a %s" % (s.strftime("%Y-%m"), e.strftime("%Y-%m")) for s, e in blocos(rec))))
    print("Defasagem aplicada as variaveis macro do BC: %d meses | variaveis macro: %d | antecedentes: %d (%s)" %
          (base["lag_macro"], base["leg_var"].shape[1], base["ant"].shape[1], ", ".join(base["ant"].columns)))
    print("Variavel descontinuada (%s) RETIRADA do modelo." % a.COL_EMPRESTIMOS)
    if base.get("sem_focus"):
        print("Expectativas do Focus: EXCLUIDAS de proposito (teste de ablacao: --sem-focus)")
    else:
        print("Expectativas do Focus: %s" % ("incluidas" if any(c.startswith("focus_") for c in base["ant"].columns) else "NAO incluidas (sem dados no cache)"))
    vazios = base["ant"].columns[base["ant"].notna().mean() < 0.5].tolist()
    if vazios:
        print("Atencao: antecedentes com menos de 50%% dos meses preenchidos: %s" % vazios)


def cmd_validar(args):
    base = monta_base(args.lag_macro, args.sem_focus)
    rec = le_rec()
    pd.set_option("display.width", 260)
    pd.set_option("display.max_columns", 40)
    print("VALIDACAO DA VERSAO 3 (fora da amostra)")
    cabecalho(base, rec)
    saidas = {}
    for h in args.horizontes:
        ev = avalia(base, rec, h)
        print("\n" + "=" * 100)
        desc = "recessao NO PROPRIO MES (o mesmo alvo do modelo legado)" if h == 0 else "recessao agora ou nos proximos %d meses" % h
        print("ALVO: %s | meses avaliados (com rotulo e Turbulencia): %d | com alvo=1: %d" %
              (desc, int((ev["y"].notna() & ev["comum"]).sum()), int(ev["y"][ev["comum"]].sum())))
        print("=" * 100)
        print("\n[1] AUC fora da amostra (0,5 = acaso). loeo = deixa um episodio de fora; walkforward = refit anual desde 2012")
        print(ev["resumo"].round(3).to_string(index=False))
        print("\n[2] Antecipacao: meses de antecedencia com que o escore passou do limiar (limiar = 10% de alarmes falsos fora da amostra)")
        print("    +Nm = alarme N meses ANTES do inicio da recessao | 0m = no mes | nao captou | n/d = sem previsao fora da amostra")
        print(ev["leads"].round(3).to_string(index=False))
        melhor = ev["melhor"]
        print("\nMelhor modelo sem Turbulencia/Absorcao (media dos dois AUC): %s" % melhor)
        saidas[h] = {"ev": ev}
        if melhor:
            try:
                pc = pesos_e_cal(base, rec, ev, melhor)
                saidas[h]["pc"] = pc
                print("\n[3] Pesos dos componentes (modelo %s + Turbulencia + Absorcao) - AUC fora da amostra" % melhor.split()[0])
                print(pc["comparacao"].round(3).to_string(index=False))
                print("    AUC_junto = todos os meses juntos (na linha aninhada mistura escalas de pesos diferentes: subestima)."
                      " AUC_media_por_episodio = media do AUC dentro de cada episodio de teste (comparavel).")
                pf = pc["comparacao"].attrs.get("pesos_por_episodio", [])
                if pf:
                    print("    Pesos escolhidos em cada rodada aninhada (episodio deixado de fora: modelo/turb/abs): " +
                          " | ".join("%s: %.1f/%.1f/%.1f" % x for x in pf))
                if pc["pesos"]:
                    print("Pesos calibrados (modelo / Turbulencia / Absorcao): %.1f / %.1f / %.1f   (documento: %.3f / %.3f / %.3f)" %
                          (pc["pesos"] + PESOS_DOC))
                print("Melhores 5 da grade:")
                print(pc["grade"].head(5).round(3).to_string(index=False))
                prob_final = pc["cal2"](pc["comb_oos"])
                lim = tabela_limiares(prob_final, ev["y"], ev["comum"])
                saidas[h]["limiares"] = lim
                print("\n[4] Semaforo sobre a probabilidade calibrada do escore combinado (fora da amostra)")
                print("    sensibilidade = % dos meses com alvo=1 acima do limite | alarme falso = % dos meses com alvo=0 acima do limite")
                print(lim.to_string(index=False))
            except RuntimeError as e:
                print("\nNao foi possivel calibrar pesos/probabilidade:", e)
    a.SAIDA.mkdir(parents=True, exist_ok=True)
    arq = a.SAIDA / ("validacao_v3%s-%s.xlsx" % ("_semfocus" if args.sem_focus else "", datetime.now().strftime("%Y-%m-%d_%H%M")))
    with pd.ExcelWriter(arq) as w:
        for h, s in saidas.items():
            s["ev"]["resumo"].to_excel(w, sheet_name="auc_h%d" % h, index=False)
            s["ev"]["leads"].to_excel(w, sheet_name="antecipacao_h%d" % h, index=False)
            if "pc" in s:
                s["pc"]["comparacao"].to_excel(w, sheet_name="pesos_h%d" % h, index=False)
                s["pc"]["grade"].head(30).to_excel(w, sheet_name="grade_pesos_h%d" % h, index=False)
                s["limiares"].to_excel(w, sheet_name="limiares_h%d" % h, index=False)
    print("\nArquivo gerado:", arq)
    print("LEMBRETES: so 4 episodios de recessao; rotulo termina em %s; o AUC do 'loeo' usa o futuro para prever o passado"
          " (o 'walkforward' nao, mas so testa 2014 e 2020)." % rec.index.max().strftime("%Y-%m"))
    print("Pronto. Copie TODO este texto e cole na conversa.")


def cmd_rodar(args):
    base = monta_base(args.lag_macro)
    rec = le_rec()
    h = args.horizonte
    print("VERSAO 3 - escore com alvo de %d meses" % h)
    cabecalho(base, rec)
    ev = avalia(base, rec, h, so_modelo=(None if args.modelo == "auto" else args.modelo))
    if args.modelo != "auto":
        melhor = [n for n in MODELOS if n.startswith(args.modelo)]
        melhor = melhor[0] if melhor else None
        if melhor is None:
            raise RuntimeError("Modelo '%s' nao existe. Opcoes: %s" % (args.modelo, ", ".join(n.split()[0] for n in MODELOS)))
    else:
        melhor = ev["melhor"]
    if melhor is None:
        raise RuntimeError("Nao consegui escolher um modelo (poucos dados fora da amostra).")
    print("Modelo usado como componente de probabilidade: %s" % melhor)
    pc = pesos_e_cal(base, rec, ev, melhor)
    if args.pesos == "doc":
        pesos = PESOS_DOC
    elif args.pesos == "calibrados":
        pesos = pc["pesos"] if pc["pesos"] else PESOS_DOC
    else:
        pesos = tuple(float(x) for x in args.pesos.split(","))
    print("Pesos (modelo / Turbulencia / Absorcao): %.3f / %.3f / %.3f" % pesos)
    print("AUC fora da amostra das combinacoes (alvo %dm):" % h)
    print(pc["comparacao"].round(3).to_string(index=False))

    pr = ev["preds"][melhor]
    y, idx = ev["y"], base["idx"]
    ok = y.notna() & pr["valid"]
    modelo = build(pr["est"]).fit(pr["F"][ok], y[ok].astype(int))
    p_all = pd.Series(np.nan, index=idx)
    p_all[pr["valid"]] = modelo.predict_proba(pr["F"][pr["valid"]])[:, 1]
    p_cal = pc["cal1"](p_all)
    ts, ab = base["tsas"]["turb_esc"], base["tsas"]["abs_esc"]
    comb = pesos[0] * p_cal + pesos[1] * ts + pesos[2] * ab
    comb_oos = pd.Series(np.nan, index=idx)
    comp = pc["comp"]
    comb_oos[comp.index] = pesos[0] * comp["p"] + pesos[1] * comp["ts"] + pesos[2] * comp["ab"]
    cal2 = Cal(comb_oos, y)
    escore = cal2(comb)
    v2 = PESOS_DOC[0] * base["p_leg"] + PESOS_DOC[1] * ts + PESOS_DOC[2] * ab

    serie = pd.DataFrame(index=idx)
    serie["p_modelo_cal_pct"] = (p_cal * 100).round(2)
    serie["p_modelo_fora_amostra_pct"] = (pc["cal1"](pr["loeo"]) * 100).round(2)
    serie["escore_v3_pct"] = (escore * 100).round(2)
    serie["escore_v3_fora_amostra_pct"] = (cal2(comb_oos) * 100).round(2)
    serie["escore_v2_pct"] = (v2 * 100).round(2)
    serie["alvo_observado"] = y
    serie["Faixa_50_55"] = serie["escore_v3_pct"].map(lambda v: None if pd.isna(v) else ("Baixa" if v < FAIXA_ATENCAO else ("Atencao" if v < FAIXA_ALTA else "Alta")))
    serie["Faixa_modelo_50_55"] = serie["p_modelo_cal_pct"].map(lambda v: None if pd.isna(v) else ("Baixa" if v < FAIXA_ATENCAO else ("Atencao" if v < FAIXA_ALTA else "Alta")))
    serie["previsao_sem_rotulo"] = y.isna()
    serie.index.name = "Data"
    serie = serie[serie["p_modelo_cal_pct"].notna()]

    prob_oos = cal2(comb_oos)
    lim = tabela_limiares(prob_oos, y, ev["comum"])
    print("\nSemaforo sobre a probabilidade calibrada (fora da amostra):")
    print(lim.to_string(index=False))
    t = serie[["p_modelo_cal_pct", "escore_v3_pct", "escore_v2_pct", "Faixa_50_55", "previsao_sem_rotulo"]].tail(14).copy()
    t.index = t.index.strftime("%Y-%m")
    print("\nULTIMOS 14 MESES (previsao_sem_rotulo=True: depois de %s, sem como verificar)" % (rec.index.max() - pd.DateOffset(months=h)).strftime("%Y-%m"))
    print(t.to_string())

    a.SAIDA.mkdir(parents=True, exist_ok=True)
    carimbo = datetime.now().strftime("%Y-%m-%d_%H%M")
    arq = a.SAIDA / ("escore_v3_h%d-%s.xlsx" % (h, carimbo))
    param = pd.DataFrame([
        ("Gerado em", datetime.now().strftime("%Y-%m-%d %H:%M")), ("Horizonte (meses)", h), ("Modelo", melhor),
        ("Pesos modelo/turb/abs", "%.3f / %.3f / %.3f" % pesos), ("Defasagem macro (meses)", base["lag_macro"]),
        ("Ultimo mes do rotulo", rec.index.max().strftime("%Y-%m")),
        ("Faixas", "Baixa < %d | Atencao %d-%d | Alta >= %d" % (FAIXA_ATENCAO, FAIXA_ATENCAO, FAIXA_ALTA, FAIXA_ALTA)),
        ("Variavel retirada", a.COL_EMPRESTIMOS + " (SGS 23063, descontinuada)"),
        ("Variaveis antecedentes", ", ".join(base["ant"].columns)),
    ], columns=["Parametro", "Valor"])
    with pd.ExcelWriter(arq) as w:
        serie.reset_index().assign(Data=lambda x: x["Data"].dt.date).to_excel(w, sheet_name="serie_v3", index=False)
        param.to_excel(w, sheet_name="parametros", index=False)
        pc["comparacao"].to_excel(w, sheet_name="pesos", index=False)
        lim.to_excel(w, sheet_name="limiares", index=False)
        ev["resumo"].to_excel(w, sheet_name="auc", index=False)
        ev["leads"].to_excel(w, sheet_name="antecipacao", index=False)
    pdir = a.PICKLE / "v3"
    pdir.mkdir(parents=True, exist_ok=True)
    import sklearn
    arq_pkl = pdir / ("modelo_v3_h%d_%s.pkl" % (h, carimbo))
    with open(arq_pkl, "wb") as f:
        pickle.dump({"modelo": modelo, "cal_modelo": pc["cal1"], "cal_escore": cal2, "pesos": pesos, "colunas": list(pr["F"].columns),
                     "horizonte": h, "nome": melhor, "sklearn": sklearn.__version__, "treinado_com_rotulo_ate": rec.index.max()}, f)
    print("\nArquivos gerados:\n  ", arq, "\n  ", arq_pkl)
    print("Pronto. Copie TODO este texto e cole na conversa.")


def main():
    ap = argparse.ArgumentParser(description="Risco Sistemico Brasil - versao 3")
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("baixar", help="baixa as variaveis antecedentes (usa a internet)")
    b.add_argument("--so-focus", action="store_true", help="baixa apenas o Focus (mantem o resto da copia local)")
    sub.add_parser("importar-focus", help="le CSVs do Focus baixados no navegador (pasta atualizacao\\focus_manual)")
    sub.add_parser("diagnostico-focus", help="testa a rede ate o servidor do Focus (olinda.bcb.gov.br)")
    v = sub.add_parser("validar", help="valida modelos fora da amostra (padrao H=6 e H=12) e calibra pesos")
    v.add_argument("--lag-macro", type=int, default=LAG_MACRO)
    v.add_argument("--horizontes", type=int, nargs="+", choices=[0, 6, 12], default=[6, 12],
                   help="0 = recessao no proprio mes (alvo do modelo legado); 6 e 12 = antecipado")
    v.add_argument("--sem-focus", action="store_true", help="teste de ablacao: tira as expectativas do Focus")
    r = sub.add_parser("rodar", help="ajusta o modelo escolhido e calcula o escore v3")
    r.add_argument("--horizonte", type=int, choices=[6, 12], default=12)
    r.add_argument("--modelo", default="auto", help="auto ou prefixo (M1..M5); M6 so entra como referencia")
    r.add_argument("--pesos", default="doc", help="doc | calibrados | 0.4,0.4,0.2")
    r.add_argument("--lag-macro", type=int, default=LAG_MACRO)
    args = ap.parse_args()
    try:
        {"baixar": cmd_baixar, "importar-focus": cmd_importar_focus, "diagnostico-focus": cmd_diagnostico_focus,
         "validar": cmd_validar, "rodar": cmd_rodar}[args.cmd](args)
    except RuntimeError as e:
        print("\nPAROU:", e)
        sys.exit(1)


if __name__ == "__main__":
    main()
