# -*- coding: utf-8 -*-
"""
painel_dados.py - Passo 2 do painel de paises: variaveis ANTECEDENTES de cada pais e cobertura.

Baixa da OCDE (mensal, por pais):
  CLI     Indicador Antecedente Composto (DSD_STES@DF_CLI, medida LI, ajustado por amplitude)
  SHARE   Indice de precos de acoes (DSD_STES@DF_FINMARK)
  IRLT    Juros de longo prazo, titulos de 10 anos (DF_FINMARK)
  IR3TIB  Taxa interbancaria de 3 meses (DF_FINMARK)
E mostra, por pais, desde quando cada variavel existe e quantos episodios de recessao tecnica o pais tem
(sem os agregados Zona do Euro e Uniao Europeia, que no passo anterior estavam contados em duplicidade).

Comandos (da pasta raiz do projeto, ambiente .venv311):
  .venv311\\Scripts\\python.exe src\\models\\painel_dados.py baixar
  .venv311\\Scripts\\python.exe src\\models\\painel_dados.py cobertura

Precisa do atualiza_risco.py na mesma pasta e do painel_pib.pkl (criado pelo painel_paises.py baixar).
Grava so em atualizacao\\cache\\painel_vars.pkl e atualizacao\\saida\\.

CUIDADO: o CLI e revisado pela OCDE depois de publicado. Um teste com o CLI de hoje usa informacao que nao existia
na epoca (ele sera mais bonito no passado do que foi em tempo real). Os juros e as acoes nao sao revisados.
"""
import argparse
import io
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

CACHE_PIB = a.CACHE / "painel_pib.pkl"
CACHE_VARS = a.CACHE / "painel_vars.pkl"
BASE = "https://sdmx.oecd.org/public/rest/data/"
FLUXO_CLI = "OECD.SDD.STES,DSD_STES@DF_CLI,"
FLUXO_FIN = "OECD.SDD.STES,DSD_STES@DF_FINMARK,"
CHAVE_CLI = ".".join(["", "M", "LI", "", "", "AA", "", "", "H"])
CHAVE_FIN = ".".join(["", "M", "IRLT+IR3TIB+SHARE", "", "", "", "", "", ""])
AGREGADOS = {"OECD", "OECDE", "G20", "G7", "EA", "EA19", "EA20", "EA21", "EU", "EU27", "EU27_2020", "EU28", "USMCA", "NAFTA", "OECDAM",
             "OECDSO", "OECDAO", "WLD", "A5M", "G-20", "NMEC", "OECD_NMEC", "BRIICS", "EA20_EXCL"}
INICIO = pd.Period("1995Q1", freq="Q")
DESTAQUES = ["BRA", "MEX", "CHL", "COL", "TUR", "ZAF", "IDN", "KOR", "IND", "CHN", "ARG", "USA", "DEU", "JPN", "GBR"]


def _get(url, tent=3):
    import requests
    ult = ""
    for t in range(tent):
        try:
            r = requests.get(url, timeout=300, headers={"Accept": "text/csv"})
            if r.status_code >= 400:
                ult = "HTTP %d: %s" % (r.status_code, r.text[:200].replace("\n", " "))
                if r.status_code in (400, 404):
                    break
                time.sleep(3 * (t + 1))
                continue
            return r.content, ""
        except Exception as e:  # noqa
            ult = str(e)[:200]
            time.sleep(3 * (t + 1))
    return None, ult


def _baixa(fluxo, chave):
    url = "%s%s/%s?dimensionAtObservation=AllDimensions&format=csvfilewithlabels" % (BASE, fluxo, chave)
    cont, erro = _get(url)
    if cont is None:
        raise RuntimeError("%s: %s" % (fluxo.split(",")[1], erro))
    return pd.read_csv(io.BytesIO(cont), dtype=str)


def _mensal(df, medida_col):
    for c in ("REF_AREA", "TIME_PERIOD", "OBS_VALUE"):
        if c not in df.columns:
            raise RuntimeError("Coluna '%s' ausente. Colunas: %s" % (c, list(df.columns)[:25]))
    df = df[~df["REF_AREA"].isin(AGREGADOS)].copy()
    df["m"] = pd.to_datetime(df["TIME_PERIOD"].str[:7] + "-01", errors="coerce")
    df["v"] = pd.to_numeric(df["OBS_VALUE"], errors="coerce")
    df = df.dropna(subset=["m", "v"])
    out = {}
    for (pais, med), g in df.groupby(["REF_AREA", medida_col]):
        s = g.drop_duplicates("m", keep="last").set_index("m")["v"].sort_index()
        out[(pais, med)] = s
    return out


def cmd_baixar(args):
    dados = {}
    print("Baixando CLI ...")
    cli = _mensal(_baixa(FLUXO_CLI, CHAVE_CLI), "MEASURE")
    for (p, m), s in cli.items():
        dados[(p, "CLI")] = s
    print("   %d paises" % len({p for p, _ in cli}))
    print("Baixando acoes e juros (pode levar alguns minutos) ...")
    fin = _mensal(_baixa(FLUXO_FIN, CHAVE_FIN), "MEASURE")
    for (p, m), s in fin.items():
        dados[(p, m)] = s
    paises = sorted({p for p, _ in dados})
    a.CACHE.mkdir(parents=True, exist_ok=True)
    with open(CACHE_VARS, "wb") as f:
        pickle.dump(dados, f)
    print("\nPaises com alguma variavel: %d | series: %d" % (len(paises), len(dados)))
    print("Cobertura dos destaques (primeiro mes - ultimo mes; '-' = nao disponivel):")
    pd.set_option("display.width", 250)
    lin = []
    for p in DESTAQUES:
        row = {"pais": p}
        for v in ("CLI", "SHARE", "IRLT", "IR3TIB"):
            s = dados.get((p, v))
            row[v] = "%s a %s" % (s.index.min().strftime("%Y-%m"), s.index.max().strftime("%Y-%m")) if s is not None and len(s) else "-"
        lin.append(row)
    print(pd.DataFrame(lin).to_string(index=False))
    print("\nCopia local:", CACHE_VARS)
    print("Pronto. Copie TODO este texto e cole na conversa.")


def episodios_pais(s, inicio=INICIO):
    s = s[s.index >= inicio]
    eps, ini, prev = [], None, None
    for q, v in s.items():
        cont = prev is not None and (q - prev).n == 1
        if v < 0:
            if ini is None or not cont:
                if ini is not None and (prev - ini).n >= 1:
                    eps.append((ini, prev))
                ini = q
            prev = q
        else:
            if ini is not None and (prev - ini).n >= 1:
                eps.append((ini, prev))
            ini, prev = None, q
    if ini is not None and (prev - ini).n >= 1:
        eps.append((ini, prev))
    return eps


def cmd_cobertura(args):
    for arq, msg in ((CACHE_PIB, "painel_paises.py baixar"), (CACHE_VARS, "painel_dados.py baixar")):
        if not arq.exists():
            raise RuntimeError("Nao achei %s. Rode antes: %s" % (arq.name, msg))
    with open(CACHE_PIB, "rb") as f:
        pib = pickle.load(f)
    with open(CACHE_VARS, "rb") as f:
        vars_ = pickle.load(f)
    nome = pib.get("nome", {})
    paises = sorted(p for p in pib["pib"] if p not in AGREGADOS)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_rows", 200)
    linhas = []
    for p in paises:
        s = pib["pib"][p]
        eps = episodios_pais(s)
        row = {"pais": p, "nome": str(nome.get(p, ""))[:20], "episodios": len(eps)}
        usa = 0
        for v in ("CLI", "SHARE", "IRLT", "IR3TIB"):
            x = vars_.get((p, v))
            row[v] = x.index.min().strftime("%Y-%m") if x is not None and len(x) else "-"
            if x is not None and len(x) and x.index.min() <= pd.Timestamp("2005-01-01"):
                usa += 1
        row["vars_desde_2005"] = usa
        linhas.append(row)
    tab = pd.DataFrame(linhas).sort_values(["vars_desde_2005", "episodios"], ascending=False)
    todos = tab["episodios"].sum()
    print("COBERTURA DO PAINEL (sem agregados: %d paises)" % len(tab))
    print("Episodios de recessao tecnica desde %s: %d (antes, com agregados, eram 232)" % (INICIO, todos))
    print("\n[1] PAISES E VARIAVEIS (valor = primeiro mes disponivel)")
    print(tab.to_string(index=False))
    for v in ("CLI", "SHARE", "IRLT", "IR3TIB"):
        n = int((tab[v] != "-").sum())
        print("  %-7s disponivel em %d paises" % (v, n))
    base_clv = tab[(tab["CLI"] != "-") & (tab["SHARE"] != "-") & (tab["IRLT"] != "-")]
    base_cl = tab[(tab["CLI"] != "-") & (tab["SHARE"] != "-")]
    print("\n[2] BASE DE MODELAGEM POSSIVEL")
    print("  Paises com CLI + acoes + juros longos: %d | episodios nesses paises: %d" % (len(base_clv), int(base_clv["episodios"].sum())))
    print("  Paises com CLI + acoes (sem juros):     %d | episodios nesses paises: %d" % (len(base_cl), int(base_cl["episodios"].sum())))
    # episodios que o CLI cobre (comecam depois do inicio do CLI do pais + 12 meses para calcular variacoes)
    cob = 0
    for p in base_cl["pais"]:
        ini = max(vars_[(p, "CLI")].index.min(), vars_[(p, "SHARE")].index.min()) + pd.DateOffset(months=12)
        cob += sum(1 for i0, _ in episodios_pais(pib["pib"][p]) if i0.to_timestamp() >= ini)
    print("  Episodios que comecam depois de ter 12 meses de CLI e acoes (utilizaveis para treinar/validar): %d" % cob)
    print("  Episodios em 2008-09 ou 2020 (crise global, nao independentes): %d de %d" % (
        sum(1 for p in base_cl["pais"] for i0, _ in episodios_pais(pib["pib"][p]) if i0.year in (2008, 2009, 2020)), int(base_cl["episodios"].sum())))
    print("\n[3] BRASIL")
    b = tab[tab["pais"] == "BRA"]
    print(b.to_string(index=False) if len(b) else "  Brasil nao esta no painel.")
    a.SAIDA.mkdir(parents=True, exist_ok=True)
    arq = a.SAIDA / ("painel_cobertura-%s.xlsx" % datetime.now().strftime("%Y-%m-%d_%H%M"))
    tab.to_excel(arq, index=False)
    print("\nArquivo gerado:", arq)
    print("LEMBRETE: o CLI e revisado pela OCDE depois de publicado; o resultado em teste historico fica mais favoravel do que seria em tempo real.")
    print("Pronto. Copie TODO este texto e cole na conversa.")


def main():
    ap = argparse.ArgumentParser(description="Painel de paises: variaveis antecedentes e cobertura")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("baixar")
    sub.add_parser("cobertura")
    args = ap.parse_args()
    try:
        {"baixar": cmd_baixar, "cobertura": cmd_cobertura}[args.cmd](args)
    except RuntimeError as e:
        print("\nPAROU:", e)
        sys.exit(1)


if __name__ == "__main__":
    main()
