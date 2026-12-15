# -*- coding: utf-8 -*-
"""
atualiza_risco.py (versao 3) - Atualizacao do Indicador de Risco Sistemico (Brasil)

Script NOVO. Nao altera nenhum arquivo original do projeto e NAO le nem grava no F:.
Reaproveita o modelo ja treinado (pickle/rf_retreino_dez24.pkl e scalers _dez24) e refaz,
mes a mes, a mesma conta do risco_sistemico.py:
  1) probabilidade do Random Forest (so aplicacao, sem retreino);
  2) Indice de Turbulencia e Taxa de Absorcao (Selic, commodities, imoveis, Ibovespa, S&P 500, juros EUA);
  3) ponderacao final (se prob > 45% vale so a prob; senao, soma ponderada; teto de 100%).

MUDANCA DESTA VERSAO: as series de MERCADO (Selic, commodities, imoveis) NAO sao mais preenchidas
com media movel depois do ultimo mes publicado. O codigo original preenchia ate 10 meses, o que criava
quedas artificiais em series que sobem (ex.: imoveis). Para voltar ao comportamento original,
use --preencher-cauda.

Como usar (rode da pasta raiz do projeto, com o ambiente .venv311):
  .venv311\\Scripts\\python.exe src\\models\\atualiza_risco.py diagnostico --imovel 21340
  .venv311\\Scripts\\python.exe src\\models\\atualiza_risco.py rodar --inicio 2025-01 --imovel 21340 --congelar-emprestimos
  .venv311\\Scripts\\python.exe src\\models\\atualiza_risco.py sensibilidade

Tudo e salvo em  <projeto>\\atualizacao\\  (cache e saida). Nada vai para o SQL Server.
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


# ----------------------------------------------------------------------------
# Caminhos (tudo relativo ao projeto, nada no F:)
# ----------------------------------------------------------------------------
def acha_raiz():
    p = Path(__file__).resolve().parent
    for cand in [p] + list(p.parents):
        if (cand / "pickle").is_dir() and (cand / "data").is_dir():
            return cand
    return Path.cwd()


RAIZ = acha_raiz()
RAW = RAIZ / "data" / "raw"
PROC = RAIZ / "data" / "processed"
FINAL = RAIZ / "data" / "final"
PICKLE = RAIZ / "pickle"
CACHE = RAIZ / "atualizacao" / "cache"
SAIDA = RAIZ / "atualizacao" / "saida"

# ----------------------------------------------------------------------------
# Series (copiadas do extrai_dados.py / risco_sistemico.py originais)
# Os nomes (com erros de digitacao) precisam ser iguais aos que o modelo conhece.
# ----------------------------------------------------------------------------
SERIES_ML = {
    'PIB (R$)': 4380, 'Venda autoveiculos': 1378, 'Consumo Energia Total': 1406, 'IGP-M': 189,
    'IPC-Br': 191, 'IPA-DI': 225, 'IPCA': 433, 'IPCA Alimentação e Bebidas': 1635, 'IPCA Habitacao': 1636,
    'IPCA Artigos de residencia': 1637, 'IPCA Vestuario': 1638, 'IPCA Transportes': 1639, 'IPCA Comuniacao': 1640,
    'IPCA Saude': 1641, 'IPCA Despesas': 1642, 'IPCA Educacao': 1643, 'IPCA 15': 7478, 'IPC-FIPE': 193,
    'IGP-DI': 190, 'IGP-10': 7447, 'INPC': 188, 'SELIC mes': 4390, 'CDI mes': 4391, 'NCC': 192,
    'IPC-Br Nucleo': 4467, 'IPCA EX0': 11427, 'IPCA EX1': 16121, 'IPCA dupla ponderacao': 16122,
    'IPCA media aparada suavizada': 4466, 'TJLP': 256, 'Base monetaria (mededia du mes)': 1785,
    'Deposito em poupanca': 1835, 'Emprestimos mensal': 23063, 'Salario minimo': 1619,
    'Capaciade instalada industrica transformacao': 28561, 'Indice commodities metal Brasil': 27576,
    'Producao de automoveis': 1374, 'Producao de caminhao': 1375, 'Producao de onibus': 1376,
    'Volume vendas varejo': 1455, 'Volume vendas varejo combustiveis e lubrificantes': 1483,
    'Voluma vendas varejo supermercado, prod aliment': 1496, 'Volume vendas varejo tecido': 1509,
    'Volume vendas varejo moveis eletro': 1522, 'Volume vendas varejo automoveis': 1548,
    'Venda automoveis': 1378, 'Consumo energia eletrica comercial': 1402,
    'Consumo energia eletrica residencial': 1403, 'Consumo energia eletrica industrial': 1404,
    'Consumo energia eletrica outros': 1405, 'NFSP total setor publico consolidado mensal': 4649,
    'NFSP total setor publico consolidado ano': 4792, 'NFSP total setor publico consolidado ano % pib': 5364,
    'Divida liquida setor publico consolidado total': 4003, 'Divida liquida setor publico consolidado interno': 4004,
    'Divida liquida setor publico consolidado externo': 4005, 'Divida liquida setor publico consolidado total %': 4513,
    'Divida liquida setor publico consolidado interno %': 4524, 'Divida liquida setor publico consolidado externo %': 4535,
}
SERIES_ACESSORIO = {'SELIC': 4390, 'Commodities': 27574, 'Imovel': 28443}
TICKERS = ["^BVSP", "^GSPC", "^IRX"]
COL_EMPRESTIMOS = "Emprestimos mensal"   # na verdade e a "Taxa de rolagem - Emprestimos diretos" (SGS 23063, descontinuada)

# Ponderacao final (igual ao _modelo_final original)
_A = np.array([[0.031610, 0.398111, 0.053686],
               [0.016751, 0.085835, 0.534042],
               [0.105641, 0.301298, 0.187660]])
PESOS = np.linalg.solve(_A, np.array([0.55, 0.55, 0.55]))
LIMITE_PROB = 0.45
# Faixas do semaforo como estao no codigo original (documento diz outra coisa: PENDENTE de confirmacao)
FAIXA_VERDE_ATE, FAIXA_AMARELA_ATE = 65, 80


def hoje_mes():
    return pd.Timestamp.today().to_period("M").to_timestamp()


def mensal(s):
    s = s.copy()
    s.index = pd.to_datetime(s.index).to_period("M").to_timestamp()
    return s.groupby(level=0).last()


# ----------------------------------------------------------------------------
# Banco Central
# ----------------------------------------------------------------------------
def baixa_serie_bcb(codigo):
    from bcb import sgs
    ultimo_erro = None
    for tentativa in range(3):
        try:
            df = sgs.get({"v": codigo})
            if df is not None and len(df) > 0:
                return df["v"]
        except Exception as e:  # noqa
            ultimo_erro = e
        time.sleep(2 * (tentativa + 1))
    try:
        df = sgs.get({"v": codigo}, start="2000-01-01")
        if df is not None and len(df) > 0:
            return df["v"]
    except Exception as e:  # noqa
        ultimo_erro = e
    raise RuntimeError(str(ultimo_erro)[:120])


def carrega_bcb(forcar=False):
    """Baixa as series do BC (uma por vez) e guarda copia local. Retorna (series_por_codigo, status)."""
    arq = CACHE / "bcb_series.pkl"
    cache = {}
    if arq.exists():
        with open(arq, "rb") as f:
            cache = pickle.load(f)
    codigos = sorted(set(SERIES_ML.values()) | set(SERIES_ACESSORIO.values()))
    status = {}
    falhas_seguidas = 0
    for cod in codigos:
        if cod in cache and not forcar:
            status[cod] = "copia local"
            continue
        if falhas_seguidas >= 3:
            status[cod] = "copia local (BC indisponivel)" if cod in cache else "FALHOU: BC indisponivel"
            continue
        try:
            bruta = baixa_serie_bcb(cod)
            irregular = bool((pd.to_datetime(bruta.index).day != 1).any())
            cache[cod] = mensal(bruta)
            status[cod] = "baixada agora" + (" [datas ajustadas p/ dia 1]" if irregular else "")
            falhas_seguidas = 0
        except Exception as e:  # noqa
            falhas_seguidas += 1
            status[cod] = ("copia local (download falhou)" if cod in cache else "FALHOU: %s" % e)
    CACHE.mkdir(parents=True, exist_ok=True)
    with open(arq, "wb") as f:
        pickle.dump(cache, f)
    return cache, status


# ----------------------------------------------------------------------------
# Yahoo Finance
# ----------------------------------------------------------------------------
def _limpa_yahoo(c):
    c = c.copy()
    c.index = pd.to_datetime(c.index).tz_localize(None).to_period("M").to_timestamp()
    c = c[~c.index.duplicated(keep="last")]
    return c[c.index < hoje_mes()]  # nao usa o mes em andamento


def carrega_yahoo(forcar=False):
    arq = CACHE / "yahoo_mensal.pkl"
    if arq.exists() and not forcar:
        return pd.read_pickle(arq), "copia local"
    ultimo_erro = None
    try:
        import yfinance as yf
        for tentativa in range(3):
            try:
                d = yf.download(TICKERS, start="2002-01-01", interval="1mo", progress=False, auto_adjust=True)
                c = _limpa_yahoo(d["Close"])
                if c.dropna(how="all").empty:
                    raise RuntimeError("Yahoo devolveu tabela vazia")
                c = c[TICKERS]
                if c.loc["2002-05-01":].isnull().values.any():
                    dd = yf.download(TICKERS, start="2002-01-01", interval="1d", progress=False, auto_adjust=True)["Close"]
                    dd.index = pd.to_datetime(dd.index).tz_localize(None)
                    ult = dd.resample("ME").last()
                    ult.index = ult.index.to_period("M").to_timestamp()
                    c = c.fillna(ult[TICKERS])
                CACHE.mkdir(parents=True, exist_ok=True)
                c.to_pickle(arq)
                return c, "baixado agora"
            except Exception as e:  # noqa
                ultimo_erro = e
                time.sleep(3 * (tentativa + 1))
    except Exception as e:  # noqa
        ultimo_erro = e
    if arq.exists():
        return pd.read_pickle(arq), "copia local (download falhou)"
    raise RuntimeError("Yahoo indisponivel: %s. Se persistir, atualize a biblioteca: "
                       ".venv\\Scripts\\uv.exe pip install --python .venv311\\Scripts\\python.exe -U yfinance"
                       % str(ultimo_erro)[:150])


# ----------------------------------------------------------------------------
# Ibovespa (planilhas manuais) e indices de mercado
# ----------------------------------------------------------------------------
def le_ibov_arquivos():
    d = pd.read_excel(RAW / "ibov.xlsx")
    s = pd.Series(d["IBOV"].values, index=pd.to_datetime(d["Data"])).sort_index()
    s = s[~s.index.duplicated(keep="last")]
    info = {"ibov.xlsx": s.index.max()}
    for arq in sorted(PROC.glob("excel_tratado-*.xlsx"), reverse=True):
        try:
            t = pd.read_excel(arq)
            if {"Data", "IBOV"} <= set(t.columns):
                s2 = pd.Series(t["IBOV"].values, index=pd.to_datetime(t["Data"])).sort_index()
                s2 = s2[~s2.index.duplicated(keep="last")]
                novos = s2.index.difference(s.index)
                if len(novos):
                    s = pd.concat([s, s2.loc[novos]]).sort_index()
                    info[arq.name] = s2.index.max()
        except Exception:  # noqa
            pass
    return s, info


def detecta_convencao(ibov_arq, yahoo, n=12):
    """O valor da planilha no rotulo do mes L e o fechamento do proprio mes L ou do mes anterior?"""
    y = yahoo["^BVSP"].dropna()
    linhas = []
    for L in ibov_arq.index[-n:]:
        v = float(ibov_arq[L])
        y0 = y.get(L, np.nan)
        y1 = y.get(L - pd.DateOffset(months=1), np.nan)
        ok0 = bool(abs(v / y0 - 1) < 0.01) if pd.notna(y0) else False
        ok1 = bool(abs(v / y1 - 1) < 0.01) if pd.notna(y1) else False
        linhas.append({"rotulo": L.strftime("%Y-%m"), "planilha": round(v), "yahoo_mesmo_mes": None if pd.isna(y0) else round(y0),
                       "yahoo_mes_anterior": None if pd.isna(y1) else round(y1), "bate_mesmo_mes": ok0, "bate_mes_anterior": ok1})
    tab = pd.DataFrame(linhas)
    validos = int(tab["yahoo_mesmo_mes"].notna().sum()) if len(tab) else 0
    c0, c1 = int(tab["bate_mesmo_mes"].sum()), int(tab["bate_mes_anterior"].sum())
    conv = None
    if validos >= 6:
        if c0 >= 0.7 * validos and c0 > c1:
            conv = "mesmo_mes"
        elif c1 >= 0.7 * validos and c1 > c0:
            conv = "mes_anterior"
    return conv, tab, (c0, c1, validos)


def monta_mercado(yahoo):
    base = pd.read_excel(RAW / "indices_mensal_close.xlsx", index_col="Date")
    base.index = pd.to_datetime(base.index).to_period("M").to_timestamp()
    base = base[~base.index.duplicated(keep="last")]
    cols = list(base.columns)
    if set(cols) != set(TICKERS):
        raise RuntimeError("Colunas inesperadas em data/raw/indices_mensal_close.xlsx: %s" % cols)
    novo = yahoo[yahoo.index > base.index.max()][cols]
    mercado = pd.concat([base, novo]).sort_index()
    return mercado[mercado.index >= "2002-05-01"]   # a ORDEM das colunas da planilha e mantida (importa p/ Absorcao)


# ----------------------------------------------------------------------------
# Modelo
# ----------------------------------------------------------------------------
def carrega_modelos():
    with open(PICKLE / "rf_retreino_dez24.pkl", "rb") as f:
        rf = pickle.load(f)
    with open(PICKLE / "scaler_turb_dez24.pkl", "rb") as f:
        st = pickle.load(f)
    with open(PICKLE / "scaler_ar_dez24.pkl", "rb") as f:
        sa = pickle.load(f)
    nomes = list(rf.feature_names_in_)
    faltam = [n for n in nomes if n != "Adj Close" and n not in SERIES_ML]
    if faltam:
        raise RuntimeError("O modelo espera colunas que o script nao conhece: %s" % faltam)
    return rf, st, sa, nomes


def aplica_congelar(df, colunas):
    """Repete o ultimo valor conhecido de series descontinuadas (so DEPOIS do ultimo dado). Retorna (df, flag por mes)."""
    flag = pd.Series(False, index=df.index)
    for c in colunas or []:
        if c in df.columns:
            ult = df[c].last_valid_index()
            if ult is None:
                continue
            m = df[c].isna() & (df.index > ult)
            df.loc[m, c] = df.loc[ult, c]
            flag = flag | m
    return df, flag


def monta_base_bcb_mercado(bcb, preencher_cauda=False):
    """Selic, commodities e imoveis. Buracos NO MEIO da serie sao preenchidos por media movel (como no original).
    Depois do ultimo mes publicado, so preenche se preencher_cauda=True (comportamento original)."""
    b3 = pd.concat([bcb[SERIES_ACESSORIO["SELIC"]].rename("SELIC"),
                    bcb[SERIES_ACESSORIO["Commodities"]].rename("Commodities"),
                    bcb[SERIES_ACESSORIO["Imovel"]].rename("Imovel")], axis=1).sort_index()
    ultimos = {c: b3[c].last_valid_index() for c in b3.columns}
    b3 = b3.fillna(b3.rolling(10, min_periods=1).mean())
    if not preencher_cauda:
        for c, ult in ultimos.items():
            if ult is not None:
                b3.loc[b3.index > ult, c] = np.nan
    return b3, ultimos


def prepara(bcb, yahoo, conv_forcada=None, congelar=None, preencher_cauda=False):
    rf, st, sa, nomes = carrega_modelos()
    faltando = ["%s (%s)" % (n, c) for n, c in list(SERIES_ML.items()) + list(SERIES_ACESSORIO.items())
                if c not in bcb or bcb[c].dropna().empty]
    if faltando:
        raise RuntimeError("Series do Banco Central sem dados: " + "; ".join(faltando[:6]))

    # --- Ibovespa para o modelo (Adj Close) ---
    ibov_arq, info_ibov = le_ibov_arquivos()
    conv, tab_conv, contagem = detecta_convencao(ibov_arq, yahoo)
    if conv_forcada:
        conv = conv_forcada
    y = yahoo["^BVSP"].dropna()
    precisa_ext = bool((y.index > ibov_arq.index.max()).any())
    if precisa_ext and conv is None:
        raise RuntimeError("Nao consegui descobrir se a planilha do Ibovespa usa o fechamento do mesmo mes ou do mes anterior "
                           "(batem: mesmo mes=%d, mes anterior=%d, de %d). Rode o 'diagnostico', me mande a tabela e depois use "
                           "--convencao mesmo_mes ou --convencao mes_anterior." % contagem)
    ibov = ibov_arq.copy()
    if precisa_ext:
        ext = y.copy()
        if conv == "mes_anterior":
            ext.index = ext.index + pd.DateOffset(months=1)
        ext = ext[ext.index > ibov_arq.index.max()]
        ibov = pd.concat([ibov_arq, ext]).sort_index()

    # --- Base do modelo de probabilidade (mesma regra do extrai_dados: preenche vazios com media movel de 4) ---
    df = pd.DataFrame({nome: bcb[cod] for nome, cod in SERIES_ML.items()}).sort_index()
    df = df.loc["2002-01-01":]
    n_estimadas = df.drop(columns=["CDI mes"]).isna().sum(axis=1)   # series sem dado em cada mes (antes de preencher)
    df = df.fillna(df.rolling(4, min_periods=1).mean())
    df, flag_cong = aplica_congelar(df, congelar)
    df = df.drop(columns=["CDI mes"])
    pre = pd.concat([ibov.rename("Adj Close"), df], axis=1).sort_index()
    ok = pre.dropna()
    X = ok[nomes]
    prob = pd.Series(rf.predict_proba(X)[:, 1], index=X.index, name="prob_ml")

    # --- Base dos indicadores acessorios (mesma regra do _base_acessorio_temp, sem preencher a cauda) ---
    b3, ultimos_mercado = monta_base_bcb_mercado(bcb, preencher_cauda=preencher_cauda)
    mercado = monta_mercado(yahoo)
    mf_full = b3.join(mercado, how="outer").dropna()

    return {"rf": rf, "st": st, "sa": sa, "nomes": nomes, "pre": pre, "X": X, "prob": prob, "mf_full": mf_full,
            "n_estimadas": n_estimadas, "flag_cong": flag_cong, "ultimos_mercado": ultimos_mercado,
            "conv": conv, "tab_conv": tab_conv, "info_ibov": info_ibov, "ibov": ibov}


def acessorios_mes(mf_full, M):
    """Turbulencia e Absorcao do mes M, usando so dados ate M (igual ao que o original fazia a cada rodada)."""
    mf = mf_full.loc[:M]
    if len(mf) < 40 or mf.index[-1] != M:
        return None, "sem dado de mercado/BC completo no mes (Selic, commodities, imoveis, Ibovespa, S&P 500, juros EUA)"
    ret = np.log(mf / mf.shift(1))
    mu = ret.mean(axis=0)
    cov = ret.cov().values
    if not np.isfinite(cov).all():
        return None, "retornos invalidos (valor zero ou negativo em alguma serie)"
    try:
        sinv = np.linalg.inv(cov)
    except np.linalg.LinAlgError:
        return None, "matriz de covariancia nao inversivel"
    d = (ret - mu).values[-1]
    turb = float(np.sqrt(d @ sinv @ d))
    R = ret.dropna().values
    lb = 15
    n = R.shape[0] - lb
    if n < 1:
        return None, "poucos meses para a Taxa de Absorcao"
    i = n - 1  # ultima janela = a do mes M (mesma regra do _calc_ar original)
    ev = np.linalg.eigvals(np.cov(R[i:i + lb - 1, :], rowvar=False))
    ar = float(np.real(ev[1]) / np.real(np.sum(ev)))
    if not (np.isfinite(turb) and np.isfinite(ar)):
        return None, "resultado invalido na Turbulencia/Absorcao"
    return (turb, ar), None


def combina(prob, turb_s, ar_s):
    mod = PESOS[0] * prob + PESOS[1] * turb_s + PESOS[2] * ar_s
    if prob > LIMITE_PROB:
        val, regra = prob, "so o modelo (prob > 45%)"
    else:
        val, regra = mod, "ponderada (3 componentes)"
    return min(float(val), 1.0), float(mod), regra


def motivo_sem_ml(pre, M):
    if M not in pre.index:
        return "mes ainda nao existe nos dados (BC/Ibovespa)"
    linha = pre.loc[M]
    nulos = linha[linha.isna()].index.tolist()
    return "faltam dados: " + ", ".join(nulos[:4]) + ("..." if len(nulos) > 4 else "")


# ----------------------------------------------------------------------------
# Comandos
# ----------------------------------------------------------------------------
def cmd_diagnostico(args):
    print("=" * 70)
    print("DIAGNOSTICO - Risco Sistemico (nada e gravado fora de 'atualizacao\\')")
    print("Raiz do projeto:", RAIZ)
    print("Serie de imoveis em uso (SGS): %d" % SERIES_ACESSORIO["Imovel"])
    print("=" * 70)
    CACHE.mkdir(parents=True, exist_ok=True)
    SAIDA.mkdir(parents=True, exist_ok=True)

    print("\n[1] Arquivos de entrada")
    ibov_arq, info = le_ibov_arquivos()
    for k, v in info.items():
        print("  Ibovespa em %-32s ate %s" % (k, v.strftime("%Y-%m")))
    try:
        m = pd.read_excel(RAW / "indices_mensal_close.xlsx", index_col="Date")
        print("  indices_mensal_close.xlsx: colunas %s, ultimo mes %s" % (list(m.columns), pd.to_datetime(m.index).max().strftime("%Y-%m")))
    except Exception as e:  # noqa
        print("  indices_mensal_close.xlsx: ERRO ao ler (%s)" % e)
    finais = sorted(FINAL.glob("risco_sistemico_excel-*.xlsx"))
    if finais:
        f = pd.read_excel(finais[-1])
        print("  Serie original mais recente: %s (ate %s, valor %.2f)" % (finais[-1].name, pd.to_datetime(f["Data"]).max().strftime("%Y-%m"), f["Probabilidade"].iloc[-1]))

    print("\n[2] Banco Central (baixando as series; pode levar 1-3 minutos)")
    bcb, status = carrega_bcb(forcar=True)
    nomes = {}
    for n, c in list(SERIES_ML.items()) + list(SERIES_ACESSORIO.items()):
        nomes.setdefault(c, n)
    ult_cheio = hoje_mes() - pd.DateOffset(months=1)
    linhas = []
    for c, n in nomes.items():
        s = bcb.get(c)
        ultimo = s.dropna().index.max() if s is not None and not s.dropna().empty else pd.NaT
        linhas.append({"codigo": c, "serie": n, "ultimo_dado": ultimo, "status": status.get(c)})
    tabela = pd.DataFrame(linhas).sort_values("ultimo_dado")
    tabela.to_excel(SAIDA / "diagnostico_series_bcb.xlsx", index=False)
    falhas = tabela[tabela["status"].astype(str).str.startswith("FALHOU")]
    print("  Series: %d | com falha de download: %d" % (len(tabela), len(falhas)))
    for _, r in falhas.iterrows():
        print("   - FALHOU: %s (%s): %s" % (r["serie"], r["codigo"], r["status"]))
    defasadas = tabela[(tabela["ultimo_dado"] < ult_cheio) & tabela["ultimo_dado"].notna()]
    print("  Series atrasadas em relacao a %s (preenchidas por media movel no modelo, como no original): %d" % (ult_cheio.strftime("%Y-%m"), len(defasadas)))
    print("  Detalhe completo em: atualizacao\\saida\\diagnostico_series_bcb.xlsx")
    print("  Series de mercado (usadas na Turbulencia/Absorcao) - ultimo mes PUBLICADO:")
    for k, c in SERIES_ACESSORIO.items():
        s = bcb[c].dropna()
        print("   - %-12s (SGS %d): %s" % (k, c, s.index.max().strftime("%Y-%m")))

    print("\n[3] Yahoo Finance")
    try:
        yahoo, origem = carrega_yahoo(forcar=True)
        print("  %s | ultimo mes completo: %s" % (origem, yahoo.dropna(how="all").index.max().strftime("%Y-%m")))
        for t in TICKERS:
            print("   %-6s ultimo dado: %s" % (t, yahoo[t].dropna().index.max().strftime("%Y-%m")))
    except Exception as e:  # noqa
        print("  FALHOU:", e)
        return

    print("\n[4] Ibovespa da planilha: valor do mes ou do mes anterior?")
    conv, tab, (c0, c1, validos) = detecta_convencao(ibov_arq, yahoo)
    print(tab.to_string(index=False))
    print("  Batem com o mesmo mes: %d | com o mes anterior: %d | linhas comparaveis: %d" % (c0, c1, validos))
    print("  Convencao detectada:", conv if conv else "NAO CONSEGUI DECIDIR (me mande esta tabela)")

    print("\n[5] Ate que mes da para calcular?")
    try:
        d = prepara(bcb, yahoo, congelar=[COL_EMPRESTIMOS], preencher_cauda=args.preencher_cauda)
        print("  Probabilidade (modelo): ate %s" % d["prob"].index.max().strftime("%Y-%m"))
        print("  Turbulencia/Absorcao (mercado, sem preencher a cauda): ate %s" % d["mf_full"].index.max().strftime("%Y-%m"))
        print("  Pesos da ponderacao no codigo (modelo, turbulencia, absorcao): %s" % np.round(PESOS, 4))
    except Exception as e:  # noqa
        print("  Nao foi possivel preparar os dados:", e)
    print("\nPronto. Copie TODO este texto e cole na conversa.")


def cmd_sensibilidade(args):
    """Mede o quanto a probabilidade do modelo muda se a serie descontinuada (23063) variar."""
    bcb, _ = carrega_bcb(forcar=False)
    yahoo, _ = carrega_yahoo(forcar=False)
    d = prepara(bcb, yahoo, congelar=[COL_EMPRESTIMOS])
    rf, X, nomes = d["rf"], d["X"], d["nomes"]
    imp = pd.Series(rf.feature_importances_, index=nomes).sort_values(ascending=False)
    pos = list(imp.index).index(COL_EMPRESTIMOS) + 1
    print("SENSIBILIDADE a '%s' (SGS 23063 - Taxa de rolagem, descontinuada)" % COL_EMPRESTIMOS)
    print("Importancia no Random Forest: posicao %d de %d variaveis | peso %.2f%% (maior peso: '%s' %.2f%%)" %
          (pos, len(nomes), imp[COL_EMPRESTIMOS] * 100, imp.index[0], imp.iloc[0] * 100))
    ult = bcb[23063].dropna().index.max()
    hist = X[COL_EMPRESTIMOS].loc[:ult].dropna()
    cen = [("congelado (ultimo valor)", None), ("minimo historico", hist.min()), ("percentil 10", hist.quantile(0.10)),
           ("mediana", hist.median()), ("percentil 90", hist.quantile(0.90)), ("maximo historico", hist.max())]
    print("Faixa historica da serie (ate %s): min %.2f | mediana %.2f | max %.2f | ultimo valor %.2f" %
          (ult.strftime("%Y-%m"), hist.min(), hist.median(), hist.max(), hist.iloc[-1]))
    linhas = []
    for M in X.index[-8:]:
        linha = {"mes": M.strftime("%Y-%m")}
        for nome, val in cen:
            x = X.loc[[M]].copy()
            if val is not None:
                x[COL_EMPRESTIMOS] = val
            linha[nome] = round(float(rf.predict_proba(x[nomes])[:, 1][0]) * 100, 2)
        linhas.append(linha)
    tab = pd.DataFrame(linhas).set_index("mes")
    tab["amplitude"] = tab.max(axis=1) - tab.min(axis=1)
    print("\nProbabilidade do modelo (%) em cada cenario para essa variavel:")
    print(tab.to_string())
    print("\nAmplitude maxima: %.2f pontos percentuais" % tab["amplitude"].max())
    print("Pronto. Copie TODO este texto e cole na conversa.")


def le_serie_original():
    finais = sorted(FINAL.glob("risco_sistemico_excel-*.xlsx"))
    if not finais:
        return None
    f = pd.read_excel(finais[-1])
    s = pd.DataFrame({"Data": pd.to_datetime(f["Data"]), "Probabilidade_original": f["Probabilidade"].astype(float)})
    return s.drop_duplicates("Data", keep="last").set_index("Data")


def grafico(serie, caminho):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(11, 5.5))
    ax.axhspan(0, FAIXA_VERDE_ATE, color="green", alpha=0.12)
    ax.axhspan(FAIXA_VERDE_ATE, FAIXA_AMARELA_ATE, color="gold", alpha=0.25)
    ax.axhspan(FAIXA_AMARELA_ATE, 100, color="red", alpha=0.2)
    orig = serie[serie["Origem"] == "original"]
    novo = serie[serie["Origem"] == "recalculado"]
    ax.plot(serie.index, serie["Probabilidade_final"], color="#1f3a5f", lw=1.2)
    if len(orig):
        ax.scatter(orig.index, orig["Probabilidade_final"], s=14, color="#1f3a5f", label="Serie original (ate a ultima rodada de 2025)")
    if len(novo):
        ax.scatter(novo.index, novo["Probabilidade_final"], s=18, color="#d95f02", label="Recalculado neste script")
    ax.set_ylim(0, 100)
    ax.set_ylabel("Probabilidade (%)")
    ax.set_title("Risco Sistemico Brasil - probabilidade de recessao\n(faixas do codigo original: 65% / 80% - pendente de confirmacao)")
    ax.legend(loc="upper left")
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(caminho, dpi=150)
    plt.close(fig)


def cmd_rodar(args):
    SAIDA.mkdir(parents=True, exist_ok=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    print("Raiz do projeto:", RAIZ)
    print("Serie de imoveis em uso (SGS): %d%s" % (SERIES_ACESSORIO["Imovel"], "  <- original" if SERIES_ACESSORIO["Imovel"] == 28443 else "  <- TESTE, diferente do original"))
    print("Preenchimento da cauda das series de mercado: %s" % ("LIGADO (comportamento original)" if args.preencher_cauda else "desligado (so usa meses publicados)"))
    bcb, status = carrega_bcb(forcar=args.baixar)
    falhas = [c for c, s in status.items() if str(s).startswith("FALHOU")]
    if falhas:
        print("Atencao: %d series do BC sem download. Rode o 'diagnostico' para ver quais." % len(falhas))
    yahoo, origem = carrega_yahoo(forcar=args.baixar)
    print("Dados do Yahoo: %s | Dados do BC: %s" % (origem, "baixados agora" if args.baixar else "copia local"))
    cong = [COL_EMPRESTIMOS] if args.congelar_emprestimos else None
    if cong:
        print("ATENCAO: repetindo o ultimo valor conhecido de '%s' (serie descontinuada) nos meses sem dado. Premissa a validar." % COL_EMPRESTIMOS)
    d = prepara(bcb, yahoo, conv_forcada=args.convencao, congelar=cong, preencher_cauda=args.preencher_cauda)
    print("Convencao do Ibovespa da planilha:", d["conv"])
    print("Ultimo mes publicado das series de mercado: " +
          ", ".join("%s %s" % (k, v.strftime("%Y-%m")) for k, v in d["ultimos_mercado"].items() if v is not None))
    print("Turbulencia/Absorcao calculaveis ate: %s" % d["mf_full"].index.max().strftime("%Y-%m"))

    inicio = pd.Timestamp(args.inicio + "-01") if len(args.inicio) == 7 else pd.Timestamp(args.inicio)
    fim = max(d["pre"].index.max(), d["mf_full"].index.max())
    meses = pd.date_range(inicio, fim, freq="MS")
    linhas, pulados = [], []
    for M in meses:
        if M not in d["prob"].index:
            pulados.append((M, motivo_sem_ml(d["pre"], M)))
            continue
        p = float(d["prob"].loc[M])
        extra = {"n_variaveis_preenchidas": int(d["n_estimadas"].get(M, 0)),
                 "emprestimos_congelado": bool(d["flag_cong"].get(M, False))}
        res, erro = acessorios_mes(d["mf_full"], M)
        if res is None:
            if p > LIMITE_PROB:   # regra original: acima de 45% vale so o modelo, entao nao precisa dos acessorios
                linhas.append({"Data": M, "prob_modelo_pct": p * 100, "turbulencia": np.nan, "turbulencia_scalada": np.nan,
                               "absorcao": np.nan, "absorcao_scalada": np.nan, "ponderada_pct": np.nan,
                               "regra_usada": "so o modelo (prob > 45%; Turbulencia/Absorcao indisponiveis)",
                               "Probabilidade_recalculada": min(p, 1.0) * 100, **extra})
            else:
                pulados.append((M, erro + " (e a probabilidade do modelo e <= 45%, entao a regra precisaria deles)"))
            continue
        turb, ar = res
        turb_s = float(d["st"].transform(pd.DataFrame({"Turbulência": [turb]}))[0, 0])
        ar_s = float(d["sa"].transform(pd.DataFrame({"AR": [ar]}))[0, 0])
        final, mod, regra = combina(p, turb_s, ar_s)
        linhas.append({"Data": M, "prob_modelo_pct": p * 100, "turbulencia": turb, "turbulencia_scalada": turb_s,
                       "absorcao": ar, "absorcao_scalada": ar_s, "ponderada_pct": mod * 100,
                       "regra_usada": regra, "Probabilidade_recalculada": final * 100, **extra})
    if not linhas:
        print("Nenhum mes calculado. Motivos:")
        for M, m in pulados:
            print("  %s: %s" % (M.strftime("%Y-%m"), m))
        return
    comp = pd.DataFrame(linhas).set_index("Data")

    # junta com a serie original (valores ja publicados ficam como estavam)
    orig = le_serie_original()
    serie = comp[["Probabilidade_recalculada"]].copy()
    if orig is not None:
        serie = serie.join(orig, how="outer")
    else:
        serie["Probabilidade_original"] = np.nan
    serie["Probabilidade_final"] = serie["Probabilidade_original"].combine_first(serie["Probabilidade_recalculada"])
    serie["Origem"] = np.where(serie["Probabilidade_original"].notna(), "original", "recalculado")
    serie["Diferenca_recalc_menos_original"] = serie["Probabilidade_recalculada"] - serie["Probabilidade_original"]
    serie = serie.sort_index()

    # ranking de variaveis (ultimo mes calculado vs mes anterior)
    X = d["X"]
    ult = comp.index.max()
    Xu = X.loc[:ult].iloc[-2:]
    var = (Xu.pct_change().iloc[-1]).replace([np.inf, -np.inf], np.nan).abs().dropna().sort_values(ascending=False)
    var = var.rename("variacao_absoluta_pct").to_frame()
    var["variacao_absoluta_pct"] = var["variacao_absoluta_pct"] * 100
    var.insert(0, "valor_mes_anterior", Xu.iloc[0][var.index].values)
    var.insert(1, "valor_ultimo_mes", Xu.iloc[1][var.index].values)

    carimbo = datetime.now().strftime("%Y-%m-%d_%H%M")
    if SERIES_ACESSORIO["Imovel"] != 28443:
        carimbo += "_imovel%d" % SERIES_ACESSORIO["Imovel"]
    if not args.preencher_cauda:
        carimbo += "_semcauda"
    arq_xlsx = SAIDA / ("risco_sistemico_recalculado-%s.xlsx" % carimbo)
    s_out = serie.reset_index().rename(columns={"index": "Data"})
    s_out["Data"] = pd.to_datetime(s_out["Data"]).dt.date
    c_out = comp.reset_index()
    c_out["Data"] = pd.to_datetime(c_out["Data"]).dt.date
    with pd.ExcelWriter(arq_xlsx) as w:
        s_out.to_excel(w, sheet_name="serie", index=False)
        c_out.to_excel(w, sheet_name="componentes", index=False)
        var.head(15).reset_index().rename(columns={"index": "variavel"}).to_excel(w, sheet_name="variaveis_ultimo_mes", index=False)
        pd.DataFrame(pulados, columns=["Data", "motivo"]).to_excel(w, sheet_name="meses_nao_calculados", index=False)
    arq_png = SAIDA / ("risco_sistemico_grafico-%s.png" % carimbo)
    grafico(serie, arq_png)

    # ---- resumo no terminal ----
    print("\n" + "=" * 70)
    print("PESOS da ponderacao (modelo, turbulencia, absorcao): %s" % np.round(PESOS, 4))
    comum = serie.dropna(subset=["Probabilidade_original", "Probabilidade_recalculada"])
    if len(comum):
        print("\nCONFERENCIA com a serie original (%d meses em comum)" % len(comum))
        t = comum[["Probabilidade_original", "Probabilidade_recalculada", "Diferenca_recalc_menos_original"]].round(2)
        t.index = t.index.strftime("%Y-%m")
        print(t.to_string())
        print("Diferenca absoluta: media %.2f | maxima %.2f (pontos percentuais)" % (comum["Diferenca_recalc_menos_original"].abs().mean(), comum["Diferenca_recalc_menos_original"].abs().max()))
    print("\nULTIMOS MESES (regra: M = so o modelo | P = ponderada)")
    t = comp[["prob_modelo_pct", "ponderada_pct", "Probabilidade_recalculada", "n_variaveis_preenchidas"]].tail(14).copy()
    t["regra"] = np.where(comp["regra_usada"].tail(14).str.startswith("so o modelo"), "M", "P")
    t = t.round(2)
    t.index = t.index.strftime("%Y-%m")
    print(t.to_string())
    if pulados:
        print("\nMESES NAO CALCULADOS:")
        for M, m in pulados:
            print("  %s: %s" % (M.strftime("%Y-%m"), m))
    print("\nArquivos gerados:")
    print("  ", arq_xlsx)
    print("  ", arq_png)
    print("=" * 70)


def main():
    ap = argparse.ArgumentParser(description="Atualizacao do Risco Sistemico (sem F:, sem SQL)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sb = sub.add_parser("sensibilidade", help="mede o quanto o modelo depende da serie descontinuada 23063")
    sb.add_argument("--imovel", type=int, default=21340)
    dg = sub.add_parser("diagnostico", help="baixa dados, confere entradas e mostra ate que mes da para calcular")
    dg.add_argument("--imovel", type=int, default=28443, help="codigo SGS da serie de imoveis (padrao 28443 = a do codigo original)")
    dg.add_argument("--preencher-cauda", action="store_true", help="comportamento original: preenche as series de mercado com media movel depois do ultimo mes publicado")
    r = sub.add_parser("rodar", help="recalcula a serie mes a mes e gera Excel + grafico")
    r.add_argument("--inicio", default="2025-01", help="primeiro mes (AAAA-MM). Padrao 2025-01")
    r.add_argument("--baixar", action="store_true", help="forca novo download")
    r.add_argument("--congelar-emprestimos", action="store_true",
                   help="repete o ultimo valor da serie descontinuada 23063 nos meses sem dado (premissa a validar)")
    r.add_argument("--preencher-cauda", action="store_true",
                   help="comportamento original: preenche Selic/commodities/imoveis com media movel depois do ultimo mes publicado")
    r.add_argument("--convencao", choices=["mesmo_mes", "mes_anterior"], default=None)
    r.add_argument("--imovel", type=int, default=28443, help="codigo SGS da serie de imoveis (padrao 28443 = a do codigo original; teste: 21340)")
    args = ap.parse_args()
    SERIES_ACESSORIO["Imovel"] = args.imovel
    try:
        if args.cmd == "diagnostico":
            cmd_diagnostico(args)
        elif args.cmd == "sensibilidade":
            cmd_sensibilidade(args)
        else:
            cmd_rodar(args)
    except RuntimeError as e:
        print("\nPAROU:", e)
        sys.exit(1)


if __name__ == "__main__":
    main()
