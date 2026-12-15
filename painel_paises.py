# -*- coding: utf-8 -*-
"""
painel_paises.py - Passo 1 do painel de paises: quantas recessoes existem para ensinar um modelo?

Baixa da OCDE o crescimento trimestral do PIB real (tri contra tri anterior, dessazonalizado) de todos os paises
disponiveis e conta os episodios de RECESSAO TECNICA (2 ou mais trimestres seguidos de PIB negativo), uma regra
objetiva e igual para todos os paises. Nao treina modelo: so mede o material disponivel.

Comandos (da pasta raiz do projeto, ambiente .venv311):
  .venv311\\Scripts\\python.exe src\\models\\painel_paises.py baixar
  .venv311\\Scripts\\python.exe src\\models\\painel_paises.py episodios

Grava so em atualizacao\\cache\\painel_pib.pkl e atualizacao\\saida\\.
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

CACHE = a.CACHE / "painel_pib.pkl"
URL = ("https://sdmx.oecd.org/public/rest/data/OECD.SDD.NAD,DSD_NAMAIN1@DF_QNA_EXPENDITURE_GROWTH_OECD,"
       "/Q.....B1GQ......G1.?dimensionAtObservation=AllDimensions&format=csvfilewithlabels")
AGREGADOS = {"OECD", "OECDE", "G20", "G7", "EA20", "EA21", "EU27_2020", "EU27", "USMCA", "NAFTA", "OECDAM", "OECDSO", "OECDAO", "WLD", "EA19", "EU28", "OECDE_ASIA"}
INICIO = pd.Period("1995Q1", freq="Q")


def baixa():
    import requests
    ult = ""
    for t in range(3):
        try:
            r = requests.get(URL, timeout=300, headers={"Accept": "text/csv"})
            if r.status_code >= 400:
                ult = "HTTP %d: %s" % (r.status_code, r.text[:200].replace("\n", " "))
                time.sleep(3 * (t + 1))
                continue
            return r.content, ""
        except Exception as e:  # noqa
            ult = str(e)[:200]
            time.sleep(3 * (t + 1))
    return None, ult


def le_csv(conteudo):
    df = pd.read_csv(io.BytesIO(conteudo), dtype=str)
    for c in ("REF_AREA", "TIME_PERIOD", "OBS_VALUE"):
        if c not in df.columns:
            raise RuntimeError("Coluna '%s' nao encontrada. Colunas: %s" % (c, list(df.columns)[:25]))
    for c, v in (("ADJUSTMENT", "Y"), ("SECTOR", "S1"), ("UNIT_MEASURE", "PC"), ("TRANSFORMATION", "G1")):
        if c in df.columns and (df[c] == v).any():
            df = df[df[c] == v]
    nome = df.drop_duplicates("REF_AREA").set_index("REF_AREA")["Reference area"].to_dict() if "Reference area" in df.columns else {}
    df = df[~df["REF_AREA"].isin(AGREGADOS)]
    df["Q"] = pd.PeriodIndex(df["TIME_PERIOD"].str.replace("-", ""), freq="Q")
    df["v"] = pd.to_numeric(df["OBS_VALUE"], errors="coerce")
    df = df.dropna(subset=["v"]).drop_duplicates(["REF_AREA", "Q"], keep="last")
    return {p: g.set_index("Q")["v"].sort_index() for p, g in df.groupby("REF_AREA")}, nome


def episodios_pais(s, inicio=INICIO):
    """Recessao tecnica: 2 ou mais trimestres consecutivos de crescimento negativo. Devolve (primeiro negativo, ultimo negativo)."""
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


def cmd_baixar(args):
    cont, erro = baixa()
    if cont is None:
        raise RuntimeError("OCDE: %s" % erro)
    dados, nome = le_csv(cont)
    a.CACHE.mkdir(parents=True, exist_ok=True)
    with open(CACHE, "wb") as f:
        pickle.dump({"pib": dados, "nome": nome}, f)
    print("OCDE: %d paises | %.1f MB baixados" % (len(dados), len(cont) / 1e6))
    pd.set_option("display.width", 220)
    print("Primeiros e ultimos trimestres de alguns paises:")
    for p in ("BRA", "MEX", "CHL", "COL", "TUR", "KOR", "IDN", "CHN", "ZAF", "IND", "ARG", "USA"):
        if p in dados:
            s = dados[p]
            print("  %s %-22s %s a %s (%d trimestres)" % (p, str(nome.get(p, ""))[:22], s.index.min(), s.index.max(), len(s)))
        else:
            print("  %s %-22s NAO DISPONIVEL" % (p, ""))
    print("Copia local:", CACHE)
    print("Pronto. Copie TODO este texto e cole na conversa.")


def cmd_episodios(args):
    if not CACHE.exists():
        raise RuntimeError("Nao achei %s. Rode antes: painel_paises.py baixar" % CACHE.name)
    with open(CACHE, "rb") as f:
        d = pickle.load(f)
    dados, nome = d["pib"], d["nome"]
    pd.set_option("display.width", 220)
    pd.set_option("display.max_rows", 200)
    linhas, todos = [], []
    for p, s in sorted(dados.items()):
        eps = episodios_pais(s)
        cobre = s[s.index >= INICIO]
        linhas.append({"pais": p, "nome": str(nome.get(p, ""))[:26], "inicio": str(cobre.index.min()) if len(cobre) else "", "trimestres": len(cobre), "episodios": len(eps)})
        for i0, i1 in eps:
            todos.append({"pais": p, "primeiro_negativo": str(i0), "ultimo_negativo": str(i1), "trimestres": (i1 - i0).n + 1, "ano": i0.year})
    tab = pd.DataFrame(linhas).sort_values("episodios", ascending=False)
    ep = pd.DataFrame(todos)
    print("PAINEL DE PAISES - recessoes tecnicas (2+ trimestres seguidos de PIB negativo, desde %s)" % INICIO)
    print("Paises: %d | paises com ao menos 1 episodio: %d | EPISODIOS NO TOTAL: %d" % (len(tab), int((tab["episodios"] > 0).sum()), len(ep)))
    print("\n[1] EPISODIOS POR PAIS")
    print(tab.to_string(index=False))
    if len(ep):
        print("\n[2] EPISODIOS POR ANO (concentracao em crises globais: 2008-09 e 2020 puxam quase tudo?)")
        print(ep.groupby("ano").size().to_string())
        g = ep[ep["ano"].isin([2008, 2009, 2020])]
        print("  Episodios que comecam em 2008, 2009 ou 2020: %d de %d (%.0f%%)" % (len(g), len(ep), 100 * len(g) / len(ep)))
        print("  Episodios FORA desses anos (mais proximos de recessoes proprias de cada pais): %d" % (len(ep) - len(g)))
    if "BRA" in dados:
        print("\n[3] CONFERENCIA COM O BRASIL (OCDE x IBGE)")
        eb = episodios_pais(dados["BRA"])
        print("  Recessoes tecnicas do Brasil pela OCDE: %s" % ("; ".join("%s a %s" % x for x in eb) or "nenhuma"))
        arq = a.CACHE / "curva_dados.pkl"
        if arq.exists():
            with open(arq, "rb") as f:
                cb = pickle.load(f)
            if "pib_qq" in cb:
                ei = episodios_pais(cb["pib_qq"])
                print("  Recessoes tecnicas do Brasil pelo IBGE: %s" % ("; ".join("%s a %s" % x for x in ei) or "nenhuma"))
        print("  Datacao oficial (CODACE): 2008T4-2009T1, 2014T2-2016T4, 2020T1-2020T2")
    a.SAIDA.mkdir(parents=True, exist_ok=True)
    arq = a.SAIDA / ("painel_episodios-%s.xlsx" % datetime.now().strftime("%Y-%m-%d_%H%M"))
    with pd.ExcelWriter(arq) as w:
        tab.to_excel(w, sheet_name="por_pais", index=False)
        ep.to_excel(w, sheet_name="episodios", index=False)
    print("\nArquivo gerado:", arq)
    print("LEITURA: quanto mais episodios fora de 2008-09 e 2020, mais o painel ensina sobre recessoes proprias de cada pais."
          " Episodios do mesmo ano nao sao independentes (crise global), entao o numero util e menor que o total.")
    print("Pronto. Copie TODO este texto e cole na conversa.")


def main():
    ap = argparse.ArgumentParser(description="Painel de paises: contagem de recessoes")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("baixar")
    sub.add_parser("episodios")
    args = ap.parse_args()
    try:
        {"baixar": cmd_baixar, "episodios": cmd_episodios}[args.cmd](args)
    except RuntimeError as e:
        print("\nPAROU:", e)
        sys.exit(1)


if __name__ == "__main__":
    main()
