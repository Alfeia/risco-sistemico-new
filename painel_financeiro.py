# -*- coding: utf-8 -*-
"""
painel_financeiro.py - Passo 4 do painel: recessoes FINANCEIRAS x choques externos, com credito e imoveis (BIS).

Nao treina nenhum modelo. Responde, com dados, tres perguntas antes de se comprometer o desenho:
  1) Os dados existem? Credito ao setor privado (hiato credito/PIB) e precos de imoveis (BIS) por pais do painel.
  2) Quantas das recessoes do painel sao FINANCEIRAS (comecam em torno de uma crise bancaria sistemica da base do FMI)
     e quantas sao choques externos/outras?  (precisa do arquivo de crises, ver abaixo)
  3) O credito e os imoveis antecipam recessoes? E isso vale para 2008-09 (financeira), mas nao para 2020 (externa)?
     Estudo de eventos e AUC simples (sem treino), com defasagem de publicacao.

Comandos (da pasta raiz do projeto, ambiente .venv311):
  .venv311\\Scripts\\python.exe src\\models\\painel_financeiro.py baixar      (hiato e razao credito/PIB e imoveis do BIS)
  .venv311\\Scripts\\python.exe src\\models\\painel_financeiro.py crises      (analise completa)
  .venv311\\Scripts\\python.exe src\\models\\painel_financeiro.py estrutura   (mostra o formato dos arquivos de crises que voce baixou)

ARQUIVO DE CRISES BANCARIAS (baixar no navegador e salvar em  atualizacao\\crises_externas\\ ):
  FMI, Laeven e Valencia (1970-2025):  https://www.imf.org/en/publications/wp/issues/2026/05/14/systemic-banking-crises-database-1970-2025-576036
        (link "Link to data for this title" ZIP, perto do fim da pagina; pode salvar o .zip direto na pasta)
  Alternativa, Reinhart e Rogoff (Harvard):  https://www.hbs.edu/behavioral-finance-and-financial-stability/data/Pages/global.aspx
        ("Download Data Set in Excel")
  O script le .xlsx, .xls, .csv e .zip. Sem esse arquivo, as partes 1 e 3 funcionam e a parte 2 fica de fora.

Precisa de painel_modelo.py e atualiza_risco.py na mesma pasta e de painel_pib.pkl (painel_paises.py baixar).
Grava so em atualizacao\\cache\\painel_bis.pkl e atualizacao\\saida\\.
"""
import argparse
import io
import pickle
import re
import sys
import time
import warnings
import zipfile
from datetime import datetime
from difflib import get_close_matches
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import atualiza_risco as a  # noqa: E402
import painel_modelo as pm  # noqa: E402

CACHE_BIS = a.CACHE / "painel_bis.pkl"
PASTA_CRISES = a.RAIZ / "atualizacao" / "crises_externas"
API = "https://stats.bis.org/api/v2/data/dataflow/BIS/%s/%s/%s?format=csv"
LAG_CREDITO = 2      # trimestres de defasagem de publicacao do credito (BIS publica com ~2 trimestres de atraso)
LAG_IMOVEIS = 1
HORIZONTE_TRI = 4    # alvo do teste simples: recessao comeca nos proximos 4 trimestres
ISO2 = {"AR": "ARG", "AU": "AUS", "AT": "AUT", "BE": "BEL", "BR": "BRA", "CA": "CAN", "CH": "CHE", "CL": "CHL", "CN": "CHN", "CO": "COL",
        "CZ": "CZE", "DE": "DEU", "DK": "DNK", "ES": "ESP", "FI": "FIN", "FR": "FRA", "GB": "GBR", "GR": "GRC", "HK": "HKG", "HU": "HUN",
        "ID": "IDN", "IE": "IRL", "IL": "ISR", "IN": "IND", "IT": "ITA", "JP": "JPN", "KR": "KOR", "LU": "LUX", "MX": "MEX", "MY": "MYS",
        "NL": "NLD", "NO": "NOR", "NZ": "NZL", "PL": "POL", "PT": "PRT", "RU": "RUS", "SA": "SAU", "SE": "SWE", "SG": "SGP", "TH": "THA",
        "TR": "TUR", "US": "USA", "ZA": "ZAF", "EE": "EST", "LV": "LVA", "LT": "LTU", "SI": "SVN", "SK": "SVK", "HR": "HRV", "BG": "BGR",
        "RO": "ROU", "CR": "CRI", "IS": "ISL", "PE": "PER", "PH": "PHL", "RS": "SRB", "MK": "MKD", "MA": "MAR"}
ALIAS_NOMES = {"korea": "KOR", "south korea": "KOR", "korea republic of": "KOR", "czech republic": "CZE", "czechia": "CZE",
               "slovak republic": "SVK", "slovakia": "SVK", "russian federation": "RUS", "turkey": "TUR", "turkiye": "TUR",
               "united states of america": "USA", "usa": "USA", "uk": "GBR", "united kingdom": "GBR", "great britain": "GBR",
               "slovenia": "SVN", "hong kong": "HKG", "iran": "IRN", "viet nam": "VNM", "china people s republic of": "CHN"}


# ============================================================================
# DOWNLOAD BIS
# ============================================================================
def _get(url, tent=3):
    import requests
    ult = ""
    for t in range(tent):
        try:
            r = requests.get(url, timeout=300)
            if r.status_code >= 400:
                ult = "HTTP %d: %s" % (r.status_code, r.text[:200].replace("\n", " "))
                if r.status_code in (400, 404):
                    break
                time.sleep(3 * (t + 1))
                continue
            return r, ""
        except Exception as e:  # noqa
            ult = str(e)[:200]
            time.sleep(3 * (t + 1))
    return None, ult


def baixa_bis(fluxo, chaves, versoes=("1.0", "2.0", "+")):
    """O BIS re-versiona os fluxos no lugar (WS_TC e 2.0) e uma versao velha devolve tabela vazia, sem erro:
    por isso tenta varias versoes e varias chaves."""
    erros = []
    for v in versoes:
        for k in chaves:
            r, erro = _get(API % (fluxo, v, k))
            if r is None:
                erros.append("%s/%s chave '%s': %s" % (fluxo, v, k, erro))
                continue
            try:
                df = pd.read_csv(io.StringIO(r.text), dtype=str)
            except Exception as e:  # noqa
                erros.append("%s/%s: leitura do CSV falhou (%s)" % (fluxo, v, str(e)[:80]))
                continue
            if len(df) > 0 and "OBS_VALUE" in df.columns:
                return df, v, k
            erros.append("%s/%s chave '%s': tabela vazia" % (fluxo, v, k))
    raise RuntimeError("BIS %s: " % fluxo + " | ".join(erros)[:600])


def serie_tri(df, col_pais, filtros=None):
    d = df.copy()
    for c, v in (filtros or {}).items():
        if c in d.columns:
            d = d[d[c] == v]
    d["Q"] = pd.PeriodIndex(d["TIME_PERIOD"].str.replace("-", ""), freq="Q")
    d["v"] = pd.to_numeric(d["OBS_VALUE"], errors="coerce")
    d = d.dropna(subset=["v"])
    out = {}
    for pais, g in d.groupby(col_pais):
        iso = ISO2.get(pais)
        if iso:
            out[iso] = g.drop_duplicates("Q", keep="last").set_index("Q")["v"].sort_index()
    return out


def cmd_baixar(args):
    cache = {}
    print("Baixando hiato credito/PIB do BIS (WS_CREDIT_GAP) ...")
    df, ver, chave = baixa_bis("WS_CREDIT_GAP", ["....", "*"])
    print("   versao %s | chave '%s' | %d linhas" % (ver, chave, len(df)))
    for c in ("TC_BORROWERS", "TC_LENDERS", "CG_DTYPE"):
        if c in df.columns:
            print("   %-13s valores: %s" % (c, ", ".join(sorted(df[c].dropna().unique())[:12])))
    base = df
    if "TC_BORROWERS" in base.columns and (base["TC_BORROWERS"] == "P").any():
        base = base[base["TC_BORROWERS"] == "P"]
    if "TC_LENDERS" in base.columns and (base["TC_LENDERS"] == "A").any():
        base = base[base["TC_LENDERS"] == "A"]
    por_tipo = {}
    for dt, g in base.groupby("CG_DTYPE"):
        por_tipo[dt] = serie_tri(g, "BORROWERS_CTY")
    cache["gap"] = por_tipo.get("C", {})
    cache["ratio"] = por_tipo.get("A", {})
    for dt, s in por_tipo.items():
        vals = pd.concat(list(s.values())) if s else pd.Series(dtype=float)
        print("   CG_DTYPE=%s: %d paises | mediana %.1f | min %.1f | max %.1f %s" % (
            dt, len(s), vals.median() if len(vals) else np.nan, vals.min() if len(vals) else np.nan, vals.max() if len(vals) else np.nan,
            "(usado como HIATO)" if dt == "C" else ("(usado como RAZAO credito/PIB; conferir: deve ficar entre ~30 e ~300)" if dt == "A" else "")))

    print("\nBaixando precos de imoveis do BIS (WS_SPP) ...")
    try:
        d2, ver2, chave2 = baixa_bis("WS_SPP", ["*", "all"])
        print("   versao %s | chave '%s' | %d linhas | colunas: %s" % (ver2, chave2, len(d2), list(d2.columns)[:14]))
        colp = "REF_AREA" if "REF_AREA" in d2.columns else d2.columns[1]
        if "FREQ" in d2.columns:
            d2 = d2[d2["FREQ"] == "Q"]
        for c in ("VALUE", "UNIT_MEASURE"):
            if c in d2.columns:
                print("   %-13s valores: %s" % (c, ", ".join(sorted(d2[c].dropna().unique())[:12])))
        if "VALUE" in d2.columns and (d2["VALUE"] == "R").any():
            d2 = d2[d2["VALUE"] == "R"]
        # escolhe a unidade que e indice (mediana proxima de 100)
        unid = None
        if "UNIT_MEASURE" in d2.columns:
            d2["_v"] = pd.to_numeric(d2["OBS_VALUE"], errors="coerce")
            med = d2.groupby("UNIT_MEASURE")["_v"].median().dropna()
            cand = med[(med > 60) & (med < 200)]
            if len(cand):
                unid = (cand - 100).abs().idxmin()
                d2 = d2[d2["UNIT_MEASURE"] == unid]
        cache["spp"] = serie_tri(d2, colp)
        print("   unidade escolhida (indice, real): %s | paises: %d" % (unid, len(cache["spp"])))
    except RuntimeError as e:
        print("   IMOVEIS NAO BAIXADOS: %s" % str(e)[:300])
        cache["spp"] = {}
    a.CACHE.mkdir(parents=True, exist_ok=True)
    with open(CACHE_BIS, "wb") as f:
        pickle.dump(cache, f)
    pd.set_option("display.width", 220)
    print("\nCOBERTURA (primeiro trimestre - ultimo):")
    lin = []
    for p in ["BRA", "MEX", "CHL", "COL", "ZAF", "KOR", "HUN", "CZE", "POL", "RUS", "USA", "DEU", "JPN", "GBR", "ESP", "IRL"]:
        row = {"pais": p}
        for k in ("gap", "ratio", "spp"):
            s = cache.get(k, {}).get(p)
            row[k] = "%s a %s" % (s.index.min(), s.index.max()) if s is not None and len(s) else "-"
        lin.append(row)
    print(pd.DataFrame(lin).to_string(index=False))
    print("\nCopia local:", CACHE_BIS)
    print("Pronto. Copie TODO este texto e cole na conversa.")


# ============================================================================
# ARQUIVOS DE CRISES BANCARIAS
# ============================================================================
def _norm(s):
    s = str(s).lower()
    s = re.sub(r"[^a-z0-9]+", " ", s)
    return s.strip()


def _lista_arquivos():
    if not PASTA_CRISES.exists():
        return []
    return sorted([f for f in PASTA_CRISES.iterdir() if f.suffix.lower() in (".xlsx", ".xls", ".csv", ".zip")])


def _abre_tabelas(arq):
    """Devolve lista de (nome, DataFrame) com cada aba/arquivo, testando linhas de cabecalho 0 a 8."""
    out = []

    def tenta(nome, leitor):
        for h in range(0, 9):
            try:
                df = leitor(h)
            except Exception:  # noqa
                continue
            if df is not None and df.shape[1] >= 2 and df.shape[0] >= 3:
                out.append(("%s [cabecalho na linha %d]" % (nome, h), df))
                return
    if arq.suffix.lower() == ".zip":
        with zipfile.ZipFile(arq) as z:
            for n in z.namelist():
                suf = Path(n).suffix.lower()
                if suf in (".xlsx", ".xls"):
                    b = io.BytesIO(z.read(n))
                    xl = pd.ExcelFile(b)
                    for sh in xl.sheet_names:
                        tenta("%s::%s::%s" % (arq.name, n, sh), lambda h, xl=xl, sh=sh: xl.parse(sh, header=h))
                elif suf == ".csv":
                    tenta("%s::%s" % (arq.name, n), lambda h, n=n: pd.read_csv(io.BytesIO(z.read(n)), header=h, sep=None, engine="python"))
    elif arq.suffix.lower() in (".xlsx", ".xls"):
        xl = pd.ExcelFile(arq)
        for sh in xl.sheet_names:
            tenta("%s::%s" % (arq.name, sh), lambda h, sh=sh: xl.parse(sh, header=h))
    else:
        tenta(arq.name, lambda h: pd.read_csv(arq, header=h, sep=None, engine="python"))
    return out


def _mapa_nomes(nomes_painel):
    m = {}
    for iso, nome in nomes_painel.items():
        m[_norm(nome)] = iso
    m.update(ALIAS_NOMES)
    return m


def _para_iso(valor, mapa):
    v = str(valor).strip()
    if re.fullmatch(r"[A-Z]{3}", v):
        return v
    n = _norm(v)
    if n in mapa:
        return mapa[n]
    c = get_close_matches(n, list(mapa), n=1, cutoff=0.88)
    return mapa[c[0]] if c else None


def interpreta_crises(tabelas, mapa):
    """Procura, em cada tabela, o ano de inicio de crises bancarias sistemicas por pais. Devolve (dict pais->[anos], relatorio)."""
    achados, rel = {}, []
    presentes, lista_global = set(), False
    for nome, df in tabelas:
        df = df.copy()
        df.columns = [str(c).strip() for c in df.columns]
        cols = {c: _norm(c) for c in df.columns}
        c_pais = next((c for c, n in cols.items() if "country" in n or n in ("pais", "nation")), None)
        c_iso = next((c for c, n in cols.items() if n in ("iso", "iso3", "iso code", "ifs code", "code", "cc3")), None)
        if c_pais is None and c_iso is None:
            rel.append("%s: aba ignorada (sem coluna de pais; nao e a tabela de crises)" % nome)
            continue
        ccol = c_iso or c_pais
        if c_iso is None:
            df[ccol] = df[ccol].ffill()
        # formato 1: uma coluna com o ano de inicio da crise bancaria
        c_ini = next((c for c, n in cols.items() if "bank" in n and ("start" in n or "begin" in n or "onset" in n)), None)
        if c_ini is None:       # base do FMI (Laeven e Valencia): colunas 'Country' e 'Start' (ano de inicio)
            c_ini = next((c for c, n in cols.items() if n in ("start", "start year", "crisis start", "onset", "begin")), None)
            if c_ini is not None and not any(("output loss" in n or "fiscal cost" in n or "liquidity" in n or "npl" in n) for n in cols.values()) \
                    and not any("bank" in n or "crisis" in n for n in cols.values()):
                c_ini = None     # 'Start' solto em outra tabela: so aceita se a tabela parecer a de crises
        # formato 2: tabela longa com ano e indicador 0/1
        c_ano = next((c for c, n in cols.items() if n in ("year", "ano", "date")), None)
        c_flag = next((c for c, n in cols.items() if "banking crisis" in n or ("systemic" in n and "crisis" in n)), None)
        n0 = sum(len(v) for v in achados.values())
        if c_ini is not None:
            lista_global = True       # lista de crises: pais que nao aparece = pais sem crise registrada
            for _, r in df.iterrows():
                iso = _para_iso(r[ccol], mapa)
                if not iso:
                    continue
                presentes.add(iso)
                for y in re.findall(r"(19[5-9]\d|20[0-3]\d)", str(r[c_ini]).split(".")[0] if re.fullmatch(r"\d{4}\.0", str(r[c_ini])) else str(r[c_ini])):
                    achados.setdefault(iso, []).append(int(y))
        elif c_ano is not None and c_flag is not None:
            d = df[[ccol, c_ano, c_flag]].dropna()
            d[c_ano] = pd.to_numeric(d[c_ano].astype(str).str[:4], errors="coerce")
            d[c_flag] = pd.to_numeric(d[c_flag].astype(str).str.extract(r"(\d)")[0], errors="coerce")
            for pais, g in d.dropna().groupby(ccol):
                iso = _para_iso(pais, mapa)
                if not iso:
                    continue
                presentes.add(iso)
                g = g.sort_values(c_ano)
                ant = 0
                for y, f in zip(g[c_ano], g[c_flag]):
                    if f == 1 and ant == 0:
                        achados.setdefault(iso, []).append(int(y))
                    ant = f
        else:
            rel.append("%s: colunas de crise nao reconhecidas (%s)" % (nome, ", ".join(list(df.columns)[:10])))
            continue
        rel.append("%s: %d inicios de crise lidos | colunas usadas: pais='%s', %s" % (
            nome, sum(len(v) for v in achados.values()) - n0, ccol, ("inicio='%s'" % c_ini) if c_ini else ("ano='%s', crise='%s'" % (c_ano, c_flag))))
    for k in achados:
        achados[k] = sorted(set(achados[k]))
    return achados, rel, presentes, lista_global


def cmd_estrutura(args):
    arqs = _lista_arquivos()
    print("ARQUIVOS EM %s" % PASTA_CRISES)
    if not arqs:
        print("  Nenhum arquivo. Baixe a base do FMI (ou a de Harvard) e salve nessa pasta (ver o cabecalho deste script).")
        return
    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 30)
    for arq in arqs:
        print("\n== %s" % arq.name)
        try:
            for nome, df in _abre_tabelas(arq):
                print("  -- %s | %d linhas x %d colunas" % (nome, df.shape[0], df.shape[1]))
                print("     colunas: %s" % ", ".join(str(c)[:40] for c in list(df.columns)[:14]))
                print(df.head(3).to_string(max_colwidth=26)[:900])
        except Exception as e:  # noqa
            print("  erro ao abrir: %s" % str(e)[:200])
    print("\nPronto. Copie TODO este texto e cole na conversa.")


# ============================================================================
# ANALISE
# ============================================================================
def carrega_tudo(args):
    pib, nome, _ = pm.carrega()
    if not CACHE_BIS.exists():
        raise RuntimeError("Nao achei %s. Rode antes: painel_financeiro.py baixar" % CACHE_BIS.name)
    with open(CACHE_BIS, "rb") as f:
        bis = pickle.load(f)
    return pib, nome, bis


def auc(y, s):
    from sklearn.metrics import roc_auc_score
    y = np.asarray(y)
    if len(y) < 20 or len(np.unique(y)) < 2:
        return np.nan
    return float(roc_auc_score(y, s))


def grupo_episodio(p0):
    """Classifica pelo ano de inicio (so para a comparacao 2008-09 x 2020 x demais)."""
    y = p0.year
    q = p0.quarter
    if (y == 2007 and q >= 3) or y in (2008, 2009):
        return "2008-09"
    if y == 2020 or (y == 2019 and q == 4):
        return "2020"
    return "outros"


def cmd_crises(args):
    pib, nome, bis = carrega_tudo(args)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_rows", 300)
    pd.set_option("display.max_columns", 30)
    vars_ = pm.carrega()[2]
    P, info, elegiveis, excl = pm.monta_painel(pib, vars_, args.queda_min, args.fusao, 2)
    gap, ratio, spp = bis.get("gap", {}), bis.get("ratio", {}), bis.get("spp", {})
    print("PAINEL FINANCEIRO - recessoes financeiras x choques externos")
    print("Paises do painel: %d | com hiato de credito: %d | com precos de imoveis: %d" % (
        len(elegiveis), sum(1 for p in elegiveis if p in gap), sum(1 for p in elegiveis if p in spp)))
    print("Rotulo: queda minima %.1f%%, fusao %d tri | defasagem de publicacao: credito %d tri, imoveis %d tri" % (
        args.queda_min, args.fusao, LAG_CREDITO, LAG_IMOVEIS))

    # ---------------------------------------------------------------- episodios + classificacao
    eps = []
    for p in elegiveis:
        for i0, i1, q in info[p]["episodios"]:
            eps.append({"pais": p, "inicio": i0, "fim": i1, "queda_%": round(q, 1), "grupo_data": grupo_episodio(i0)})
    E = pd.DataFrame(eps)
    print("\n[1] EPISODIOS DE RECESSAO DO PAINEL: %d | por periodo: %s" % (len(E), E["grupo_data"].value_counts().to_dict()))

    mapa = _mapa_nomes(nome)
    crises, tem_crises, presentes, lista_global = {}, False, set(), False
    arqs = _lista_arquivos()
    if arqs:
        tabs = []
        for arq in arqs:
            try:
                tabs += _abre_tabelas(arq)
            except Exception as e:  # noqa
                print("   erro ao abrir %s: %s" % (arq.name, str(e)[:120]))
        crises, rel, presentes, lista_global = interpreta_crises(tabs, mapa)
        print("\n[2] CRISES BANCARIAS SISTEMICAS LIDAS DOS ARQUIVOS DE %s" % PASTA_CRISES)
        for r in rel:
            print("   " + r)
        tem_crises = bool(crises)
    else:
        print("\n[2] CRISES BANCARIAS: nenhum arquivo em %s (ver o cabecalho do script). Parte 2 omitida." % PASTA_CRISES)
    if tem_crises:
        nos_painel = {p: crises[p] for p in elegiveis if p in crises}
        total = sum(len(v) for v in nos_painel.values())
        print("   Paises do painel com ao menos uma crise bancaria: %d de %d | crises nesses paises: %d" % (len(nos_painel), len(elegiveis), total))
        anos = pd.Series([y for v in nos_painel.values() for y in v]).value_counts().sort_index()
        print("   Crises por ano de inicio: " + ", ".join("%d:%d" % (y, n) for y, n in anos.items()))
        print("   Paises do painel com crise bancaria e anos de inicio: " + "; ".join("%s %s" % (p, v) for p, v in sorted(nos_painel.items())))
        print("   Brasil: %s" % (crises.get("BRA") or ("nenhuma crise registrada" if (lista_global or "BRA" in presentes) else "AUSENTE da base (conferir o nome)")))
        sem = [p for p in elegiveis if p not in presentes]
        print("   Paises do painel que NAO aparecem na base: %s%s" % (", ".join(sem) or "nenhum",
              " (em lista de crises isso significa 'sem crise registrada'; conferir se nenhum nome deixou de casar)" if lista_global and sem else ""))

        def classifica(r, janela):
            for y in crises.get(r["pais"], []):
                if r["inicio"].year - janela[1] <= y <= r["inicio"].year - janela[0]:
                    return "financeira"
            return "externa/outra" if (lista_global or r["pais"] in presentes) else "sem dado"
        for nome_j, jan in (("crise comeca de 0 a 1 ano ANTES do inicio da recessao", (0, 1)), ("crise comeca de 1 ano antes ate 1 ano depois", (-1, 1))):
            E["tipo_%s" % jan[1]] = E.apply(lambda r, j=jan: classifica(r, j), axis=1)
            print("\n   Classificacao (%s): %s" % (nome_j, E["tipo_%s" % jan[1]].value_counts().to_dict()))
        E["tipo"] = E["tipo_%s" % 1]
        ct = pd.crosstab(E["grupo_data"], E["tipo"])
        print("\n   Tipo x periodo (janela de -1 a +1 ano):")
        print(ct.to_string())
        fin = E[E["tipo"] == "financeira"]
        print("   Recessoes financeiras: %d, das quais em 2008-09: %d, 2020: %d, outros anos: %d | paises distintos: %d" % (
            len(fin), int((fin["grupo_data"] == "2008-09").sum()), int((fin["grupo_data"] == "2020").sum()), int((fin["grupo_data"] == "outros").sum()), fin["pais"].nunique()))
        print("   Brasil: " + ("; ".join("%s (%s)" % (r["inicio"], r["tipo"]) for _, r in E[E["pais"] == "BRA"].iterrows())))
        print("   LEITURA: se so 2008-09 sobrar como recessao financeira, o modelo continua com UMA crise independente; o numero util de crises e o de 'outros anos'.")

    # ---------------------------------------------------------------- estudo de eventos
    print("\n[3] O CREDITO E OS IMOVEIS ANTECIPAM O INICIO DAS RECESSOES? (sem treino)")
    ev = []
    for _, r in E.iterrows():
        p, q0 = r["pais"], r["inicio"]
        g = gap.get(p)
        s = spp.get(p)
        row = {"pais": p, "inicio": str(q0), "grupo": r["grupo_data"]}
        if tem_crises:
            row["tipo"] = r["tipo"]
        for k in (4, 8):
            row["gap_-%dtri" % k] = float(g.get(q0 - k, np.nan)) if g is not None else np.nan
            if s is not None and len(s):
                a_, b_ = s.get(q0 - k), s.get(q0 - k - 4)
                row["imoveis_yoy_-%dtri_%%" % k] = 100 * (a_ / b_ - 1) if (a_ is not None and b_ is not None and b_ != 0) else np.nan
            else:
                row["imoveis_yoy_-%dtri_%%" % k] = np.nan
        ev.append(row)
    EV = pd.DataFrame(ev)
    cobre = EV.dropna(subset=["gap_-8tri"])
    print("   Episodios com hiato de credito disponivel 8 trimestres antes: %d de %d" % (len(cobre), len(EV)))
    resumo = []
    for gr, g in EV.groupby("grupo"):
        resumo.append({"grupo": gr, "episodios": len(g), "com_hiato": int(g["gap_-8tri"].notna().sum()),
                       "hiato_medio_-8tri": g["gap_-8tri"].mean(), "hiato_medio_-4tri": g["gap_-4tri"].mean(),
                       "%_hiato>2_-8tri": 100 * (g["gap_-8tri"].dropna() > 2).mean() if g["gap_-8tri"].notna().any() else np.nan,
                       "imoveis_yoy_medio_-4tri_%": g["imoveis_yoy_-4tri_%"].mean()})
    if tem_crises:
        for gr, g in EV.groupby("tipo"):
            resumo.append({"grupo": "tipo: " + gr, "episodios": len(g), "com_hiato": int(g["gap_-8tri"].notna().sum()),
                           "hiato_medio_-8tri": g["gap_-8tri"].mean(), "hiato_medio_-4tri": g["gap_-4tri"].mean(),
                           "%_hiato>2_-8tri": 100 * (g["gap_-8tri"].dropna() > 2).mean() if g["gap_-8tri"].notna().any() else np.nan,
                           "imoveis_yoy_medio_-4tri_%": g["imoveis_yoy_-4tri_%"].mean()})
    base_gap = pd.concat([gap[p] for p in elegiveis if p in gap]) if any(p in gap for p in elegiveis) else pd.Series(dtype=float)
    print(pd.DataFrame(resumo).round(2).to_string(index=False))
    if len(base_gap):
        print("   Referencia: hiato medio de todos os trimestres do painel = %.2f | mediana = %.2f | %% acima de 2 = %.0f%%" % (
            base_gap.mean(), base_gap.median(), 100 * (base_gap > 2).mean()))
    print("   Hiato > 2 pontos percentuais e o patamar em que o Basel III comeca a exigir colchao de capital anticiclico.")

    # ---------------------------------------------------------------- AUC simples por periodo
    print("\n[4] AUC SIMPLES (sem treino): o credito e os imoveis, conhecidos hoje, anteveem uma recessao que COMECA nos proximos %d trimestres?" % HORIZONTE_TRI)
    reg = []
    for p in elegiveis:
        starts = [(r["inicio"], r["fim"]) for _, r in E[E["pais"] == p].iterrows()]
        if not starts:
            continue
        g, s = gap.get(p), spp.get(p)
        r_ = ratio.get(p)
        qs = pd.period_range("1996Q1", "2026Q3", freq="Q")
        for q in qs:
            em_rec = any(i0 <= q <= i1 for i0, i1 in starts)
            if em_rec:
                continue
            prox = [i0 for i0, _ in starts if q < i0 <= q + HORIZONTE_TRI]
            grp = grupo_episodio(prox[0]) if prox else "nenhum"
            ult_q = pib[p].index.max()
            if prox == [] and q + HORIZONTE_TRI > ult_q:
                continue
            row = {"pais": p, "q": q, "y": 1 if prox else 0, "grupo": grp}
            row["gap"] = g.get(q - LAG_CREDITO, np.nan) if g is not None else np.nan
            row["dratio"] = (r_.get(q - LAG_CREDITO, np.nan) - r_.get(q - LAG_CREDITO - 12, np.nan)) if r_ is not None else np.nan
            if s is not None and len(s):
                a_, b_ = s.get(q - LAG_IMOVEIS), s.get(q - LAG_IMOVEIS - 4)
                row["imov"] = 100 * (a_ / b_ - 1) if (a_ is not None and b_ is not None and b_ != 0) else np.nan
            else:
                row["imov"] = np.nan
            reg.append(row)
    R = pd.DataFrame(reg)
    tabela = []
    for nome_v, col, sinal in (("hiato de credito (alto = risco)", "gap", 1), ("variacao da razao credito/PIB em 3 anos", "dratio", 1),
                               ("preco real de imoveis, var. anual (queda = risco)", "imov", -1)):
        if col not in R.columns or R[col].notna().sum() < 100:
            continue
        for gr_nome, positivos in (("todas as recessoes", None), ("so 2008-09", ["2008-09"]), ("so 2020", ["2020"]), ("sem 2008-09 e 2020", ["outros"])):
            d = R.dropna(subset=[col])
            if positivos is None:
                dd = d
            else:
                dd = d[(d["y"] == 0) | (d["grupo"].isin(positivos))]
            tabela.append({"variavel": nome_v, "positivos": gr_nome, "meses_trim": len(dd), "inicios": int(dd["y"].sum()),
                           "AUC": auc(dd["y"], sinal * dd[col].values)})
    print(pd.DataFrame(tabela).round(3).to_string(index=False) if tabela else "   Sem dados suficientes de credito/imoveis para o teste.")
    print("   AUC 0,5 = acaso. A pergunta central: o AUC de '2008-09' e bem maior que o de '2020'? Se sim, o credito separa recessao financeira de choque externo.")
    print("   Negativos = trimestres fora de recessao em que nenhuma recessao comecou nos 4 trimestres seguintes (mesmos para todos os grupos).")

    # ---------------------------------------------------------------- Brasil
    print("\n[5] BRASIL")
    if "BRA" in gap:
        gb = gap["BRA"]
        print("   Hiato credito/PIB do Brasil: ultimo valor %s = %.1f | maximo historico %.1f (%s) | minimo %.1f (%s)" % (
            gb.index.max(), gb.iloc[-1], gb.max(), gb.idxmax(), gb.min(), gb.idxmin()))
        print("   Ultimos 8 trimestres: " + ", ".join("%s: %.1f" % (q, v) for q, v in gb.tail(8).items()))
    else:
        print("   Brasil sem hiato de credito na base do BIS baixada.")
    if "BRA" in spp:
        sb = spp["BRA"]
        print("   Precos reais de imoveis do Brasil: %s a %s | variacao real em 4 trimestres no ultimo trimestre: %.1f%%" % (
            sb.index.min(), sb.index.max(), 100 * (sb.iloc[-1] / sb.iloc[-5] - 1) if len(sb) > 5 else np.nan))
    for _, r in EV[EV["pais"] == "BRA"].iterrows():
        print("   Recessao do Brasil com inicio em %s: hiato -8tri = %s | -4tri = %s" % (
            r["inicio"], "%.1f" % r["gap_-8tri"] if pd.notna(r["gap_-8tri"]) else "n/d", "%.1f" % r["gap_-4tri"] if pd.notna(r["gap_-4tri"]) else "n/d"))

    a.SAIDA.mkdir(parents=True, exist_ok=True)
    arq = a.SAIDA / ("painel_financeiro-%s.xlsx" % datetime.now().strftime("%Y-%m-%d_%H%M"))
    with pd.ExcelWriter(arq) as w:
        E.assign(inicio=E["inicio"].astype(str), fim=E["fim"].astype(str)).to_excel(w, sheet_name="episodios", index=False)
        EV.to_excel(w, sheet_name="estudo_eventos", index=False)
        pd.DataFrame(resumo).to_excel(w, sheet_name="resumo_eventos", index=False)
        if tabela:
            pd.DataFrame(tabela).to_excel(w, sheet_name="auc_simples", index=False)
        if tem_crises:
            pd.DataFrame([(p, y) for p, v in crises.items() for y in v], columns=["pais", "ano_inicio_crise"]).to_excel(w, sheet_name="crises_bancarias", index=False)
    print("\nArquivo gerado:", arq)
    print("LIMITES: o hiato do BIS vem de um filtro HP unilateral, mas a serie historica e revisada; a classificacao financeira/externa depende da base de crises e da janela;")
    print("         poucas crises financeiras independentes (muitas em 2007-09); AUC simples nao e validacao fora da amostra.")
    print("Pronto. Copie TODO este texto e cole na conversa.")


def main():
    ap = argparse.ArgumentParser(description="Painel: recessoes financeiras x choques externos, credito e imoveis")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("baixar")
    sub.add_parser("estrutura")
    c = sub.add_parser("crises")
    c.add_argument("--queda-min", type=float, default=1.0)
    c.add_argument("--fusao", type=int, default=2)
    args = ap.parse_args()
    try:
        {"baixar": cmd_baixar, "estrutura": cmd_estrutura, "crises": cmd_crises}[args.cmd](args)
    except RuntimeError as e:
        print("\nPAROU:", e)
        sys.exit(1)


if __name__ == "__main__":
    main()
