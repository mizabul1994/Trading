#!/usr/bin/env python3
"""
Robô de sinais e backtest para o OURO (XAU/USD, CFD) em velas de 5 minutos.

Setups (hora de Lisboa = hora de Londres):
  1. LONDRES - rompimento do range asiático (00:00-08:00). Entra no 1.º fecho de
     vela de 5m fora do range entre as 08:00 e as 11:00.
  2. NY      - rompimento do opening range de Nova Iorque (15 min após as 09:30 ET,
     normalmente 14:30-14:45 Lisboa). Entra entre o fim do range e as 17:00 de Lisboa.

O ouro passou de ~1.200 para ~4.800 USD, por isso o stop é medido pela
volatilidade (ATR diário de 14 dias) e não em pontos fixos:
  - stop no lado oposto do range ("oposto") ou no meio do range ("meio");
  - só entra se o stop estiver entre 0,10 e 0,60 do ATR diário.

Gestão de risco (como no US100):
  - 2% do capital por trade; quantidade = risco / (distância do stop + spread);
  - alvo em X R; opcionalmente metade sai em +1R e o stop sobe para a entrada;
  - um trade de cada vez; tudo fecha antes das 20:55 de Lisboa (15:55 ET);
  - paragem diária com 2 perdas seguidas ou -4%.
  - Spread por defeito: 0,02% do preço (≈0,25 USD a 1.250, ≈0,95 USD a 4.750).

Modos:
  python robo_ouro.py --csv XAU_5m_data.csv --tz Europe/Athens --backtest --inicio 2015-01-01
  python robo_ouro.py --csv XAU_5m_data.csv --tz Europe/Athens --validar     # escolhe em 2015-2021, testa em 2022+
  python robo_ouro.py --csv XAU_5m_data.csv --tz Europe/Athens --replay --dia 2026-01-28
  python robo_ouro.py --yahoo GC=F --ajuste -20                              # ao vivo (futuro do ouro)

O robô não coloca ordens: envia o ticket para colocares na app.
Ferramenta de estudo: resultados passados não garantem resultados futuros.
"""

from __future__ import annotations

import argparse
import itertools
import math
import sys
import time as relogio
from dataclasses import dataclass, replace
from datetime import time
from pathlib import Path

import numpy as np
import pandas as pd

from backtest_us100 import carregar_csv, carregar_yahoo
from robo_us100 import Evento, Notificador, pt

NY = "America/New_York"
LX = "Europe/Lisbon"          # = hora de Londres


# --------------------------------------------------------------------------- #
# Parâmetros
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Params:
    capital: float = 5000.0
    risco_pct: float = 0.02
    spread_pct: float = 0.0002          # spread como fração do preço
    spread_fixo: float | None = None    # ou um valor fixo em USD
    setups: tuple = ("londres", "ny")
    alvo_r: float = 2.0
    parcial: bool = True                # metade em +1R e stop para a entrada
    usar_vies: bool = True              # só a favor da tendência do diário (médias 20/50)
    stop_modo: str = "oposto"           # "oposto" ou "meio" do range
    stop_min_atr: float = 0.10
    stop_max_atr: float = 0.60
    perdas_max: int = 2
    perda_dia: float = 0.04
    qtd_passo: float = 0.01
    ajuste: float = 0.0                 # USD a somar aos preços da fonte (ex.: futuro → CFD)

    def spread(self, preco: float) -> float:
        return self.spread_fixo if self.spread_fixo is not None else preco * self.spread_pct


# Janelas (hora de Lisboa/Londres, exceto as de NY)
ASIA_FIM = time(8, 0)
LONDRES_FIM = time(11, 0)
NY_ABRE, NY_OR_FIM, NY_ENTRADA_FIM = time(9, 30), time(9, 45), time(12, 0)   # ET
SAIDA_ET = time(15, 55)


# --------------------------------------------------------------------------- #
# Preparação dos dados
# --------------------------------------------------------------------------- #
def preparar(bruto: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Devolve as velas (com hora de Lisboa e de NY) e o diário com ATR e viés."""
    df = bruto[["open", "high", "low", "close"]].copy()
    df = df[~df.index.duplicated()].sort_index()
    lx = df.index.tz_convert(LX)
    ny = df.index.tz_convert(NY)
    df["dia"] = lx.date
    df["t_lx"] = lx.time
    df["t_ny"] = ny.time
    df = df[lx.dayofweek < 5]

    d = df.groupby("dia").agg(high=("high", "max"), low=("low", "min"), close=("close", "last"))
    tr = pd.concat([d["high"] - d["low"], (d["high"] - d["close"].shift()).abs(),
                    (d["low"] - d["close"].shift()).abs()], axis=1).max(axis=1)
    d["atr"] = tr.rolling(14).mean()
    d["sma20"] = d["close"].rolling(20).mean()
    d["sma50"] = d["close"].rolling(50).mean()
    vies = np.where((d["close"] > d["sma20"]) & (d["sma20"] > d["sma50"]), 1,
                    np.where((d["close"] < d["sma20"]) & (d["sma20"] < d["sma50"]), -1, 0))
    d["vies"] = pd.Series(vies, index=d.index).where(d["sma50"].notna())
    # o que se usa HOJE vem de ONTEM
    ctx = pd.DataFrame({"atr": d["atr"].shift(), "vies": d["vies"].shift(),
                        "pdh": d["high"].shift(), "pdl": d["low"].shift()})
    return df, ctx


# --------------------------------------------------------------------------- #
# Um dia, vela a vela (igual no backtest, no replay e ao vivo)
# --------------------------------------------------------------------------- #
def simular_dia(dia: pd.DataFrame, ctx: pd.Series, p: Params, capital: float, dia_completo: bool = False):
    """Devolve (trades, eventos) do dia. Só usa velas já fechadas."""
    trades, eventos = [], []
    if dia.empty or pd.isna(ctx.get("atr")):
        return trades, eventos
    atr = float(ctx["atr"])
    vies = 0 if pd.isna(ctx["vies"]) else int(ctx["vies"])
    aj = p.ajuste

    idx = dia.index
    o, h, l, c = (dia[k].to_numpy() for k in ("open", "high", "low", "close"))
    t_lx, t_ny = dia["t_lx"].to_numpy(), dia["t_ny"].to_numpy()
    fecho = idx + pd.Timedelta(minutes=5)

    asia = (t_lx < ASIA_FIM)
    ny_or = (t_ny >= NY_ABRE) & (t_ny < NY_OR_FIM)
    ranges = {}
    asia_ok = asia.sum() >= 24                   # pelo menos 2h de velas na Ásia

    cap_ini, perdas, parado, pos = capital, 0, False, None
    feito = {s: False for s in p.setups}
    niveis_enviados = set()

    for i in range(len(dia)):
        # ---------- gerir o trade aberto ----------
        if pos is not None:
            d = pos["dir"]
            saida = motivo = None
            if (d == 1 and l[i] <= pos["stop"]) or (d == -1 and h[i] >= pos["stop"]):
                saida, motivo = pos["stop"], ("stop na entrada" if pos["parcial_feita"] else "stop")
            else:
                if p.parcial and not pos["parcial_feita"] and pos["q1"] > 0 and \
                        ((d == 1 and h[i] >= pos["a1"]) or (d == -1 and l[i] <= pos["a1"])):
                    pos["parcial_feita"] = True
                    pos["realizado"] += (pos["a1"] - pos["entrada"]) * d * pos["q1"]
                    pos["q_aberta"] -= pos["q1"]
                    pos["stop"] = pos["entrada"]
                    eventos.append(Evento(fecho[i], "alvo1",
                                          f"✅ +1R atingido ({pt(pos['a1'] + aj, 2)}): a ordem 1 fechou. "
                                          f"Sobe o stop da ordem 2 para {pt(pos['entrada'] + aj, 2)}.",
                                          {"setup": pos["setup"]}))
                if (d == 1 and h[i] >= pos["a2"]) or (d == -1 and l[i] <= pos["a2"]):
                    saida, motivo = pos["a2"], "alvo"
                elif t_ny[i] >= SAIDA_ET or (dia_completo and i == len(dia) - 1):
                    saida, motivo = c[i], "fecho do dia"
            if saida is not None:
                bruto = pos["realizado"] + (saida - pos["entrada"]) * d * pos["q_aberta"]
                res = bruto - pos["custo"]
                capital += res
                perdas = perdas + 1 if res < 0 else 0
                tr = {"data": pos["data"], "setup": pos["setup"],
                      "direcao": "Comprar" if d == 1 else "Vender",
                      "hora_entrada_lisboa": pos["hora"].tz_convert(LX).strftime("%H:%M"),
                      "entrada": round(pos["entrada"] + aj, 2), "stop": round(pos["stop_ini"] + aj, 2),
                      "alvo": round(pos["a2"] + aj, 2), "quantidade": pos["qtd"],
                      "hora_saida_lisboa": fecho[i].tz_convert(LX).strftime("%H:%M"),
                      "preco_saida": round(saida + aj, 2), "motivo_saida": motivo,
                      "resultado_usd": round(res, 2), "resultado_R": round(res / pos["risco"], 3),
                      "stop_atr": round(pos["dist"] / atr, 3)}
                trades.append(tr)
                emo = "💰" if res > 0 else "❌"
                eventos.append(Evento(fecho[i], "saida",
                                      f"{emo} {tr['setup']} fechado — {motivo} a {pt(saida + aj, 2)}: "
                                      f"{res:+.0f} USD ({'+' if tr['resultado_R'] >= 0 else ''}"
                                      f"{pt(tr['resultado_R'], 2)}R). Dia: {capital - cap_ini:+.0f} USD.", tr))
                pos = None
                if perdas >= p.perdas_max or capital - cap_ini <= -p.perda_dia * cap_ini:
                    parado = True
                    eventos.append(Evento(fecho[i], "paragem",
                                          "🛑 Limite diário atingido (2 perdas seguidas ou −4%). "
                                          "Hoje não há mais trades.", {}))

        # ---------- níveis ----------
        if asia_ok and "londres" in p.setups and "londres" not in niveis_enviados and t_lx[i] >= ASIA_FIM:
            niveis_enviados.add("londres")
            ranges["londres"] = (h[:i][asia[:i]].max(), l[:i][asia[:i]].min())
            eventos.append(Evento(idx[i], "niveis", _texto_niveis(dia, i, ranges["londres"], atr, vies, ctx, p,
                                                                  "Range asiático (00:00–08:00)"), {}))
        if "ny" in p.setups and "ny" not in ranges and NY_OR_FIM <= t_ny[i] < SAIDA_ET \
                and ny_or[:i].sum() >= 2:                      # só velas já fechadas
            ranges["ny"] = (h[:i][ny_or[:i]].max(), l[:i][ny_or[:i]].min())
            eventos.append(Evento(idx[i], "niveis", _texto_niveis(dia, i, ranges["ny"], atr, vies, ctx, p,
                                                                  "Opening range de NY (15 min)"), {}))

        if pos is not None or parado or i == 0:
            continue

        # ---------- sinais ----------
        for setup in p.setups:
            if feito[setup] or setup not in ranges:
                continue
            if setup == "londres":
                na_janela = ASIA_FIM <= t_lx[i] < LONDRES_FIM
            else:
                na_janela = NY_OR_FIM <= t_ny[i] < NY_ENTRADA_FIM
            if not na_janela:
                continue
            alto, baixo = ranges[setup]
            d = 1 if (c[i] > alto >= c[i - 1]) else (-1 if c[i] < baixo <= c[i - 1] else 0)
            if d == 0:
                continue
            feito[setup] = True                    # só o 1.º rompimento de cada setup conta
            nome = setup.upper()
            if p.usar_vies and vies != d:
                eventos.append(Evento(fecho[i], "fora_regras",
                                      f"⚪ {nome} {'compra' if d == 1 else 'venda'} ignorado: contra a "
                                      f"tendência do diário.", {"setup": nome, "motivo": "contra a tendência"}))
                continue
            entrada = c[i]
            stop = (baixo if d == 1 else alto) if p.stop_modo == "oposto" else (alto + baixo) / 2
            dist = (entrada - stop) * d
            if not (p.stop_min_atr * atr <= dist <= p.stop_max_atr * atr):
                eventos.append(Evento(fecho[i], "fora_regras",
                                      f"⚪ {nome} ignorado: stop de {pt(dist, 2)} USD = "
                                      f"{pt(dist / atr, 2)} ATR (fora de {pt(p.stop_min_atr, 2)}–{pt(p.stop_max_atr, 2)}).",
                                      {"setup": nome, "motivo": "stop fora do intervalo"}))
                continue
            sp = p.spread(entrada)
            qtd = math.floor(capital * p.risco_pct / (dist + sp) / p.qtd_passo + 1e-9) * p.qtd_passo
            if qtd < p.qtd_passo:
                continue
            q1 = math.floor(qtd / 2 / p.qtd_passo + 1e-9) * p.qtd_passo if p.parcial else 0.0
            if q1 < p.qtd_passo or qtd - q1 < p.qtd_passo:
                q1 = 0.0
            pos = {"data": dia["dia"].iloc[0], "setup": nome, "dir": d, "hora": fecho[i],
                   "entrada": entrada, "stop": stop, "stop_ini": stop, "dist": dist,
                   "a1": entrada + d * dist, "a2": entrada + d * dist * p.alvo_r,
                   "qtd": round(qtd, 2), "q1": round(q1, 2), "q_aberta": round(qtd, 2),
                   "parcial_feita": False, "realizado": 0.0, "custo": sp * qtd,
                   "risco": (dist + sp) * qtd}
            eventos.append(Evento(fecho[i], "sinal", _ticket(pos, p, capital, atr),
                                  {"setup": nome, "direcao": "Comprar" if d == 1 else "Vender",
                                   "entrada": round(entrada + aj, 2), "stop": round(stop + aj, 2),
                                   "alvo1": round(pos["a1"] + aj, 2), "alvo2": round(pos["a2"] + aj, 2),
                                   "quantidade": pos["qtd"]}))
            break
    return trades, eventos


def _texto_niveis(dia, i, rng, atr, vies, ctx, p: Params, titulo: str) -> str:
    aj = p.ajuste
    nome = {1: "LONG (diário acima das médias 20/50)", -1: "SHORT (diário abaixo das médias 20/50)",
            0: "NEUTRO (não opera com filtro de tendência)"}[vies]
    return "\n".join([
        f"🥇 OURO — {dia.index[i].tz_convert(LX):%d/%m/%Y %H:%M} · níveis",
        f"Viés: {nome}",
        f"{titulo}: {pt(rng[0] + aj, 2)} / {pt(rng[1] + aj, 2)} (amplitude {pt(rng[0] - rng[1], 2)} USD)",
        f"ATR diário: {pt(atr, 2)} USD · PDH {pt(ctx['pdh'] + aj, 2)} · PDL {pt(ctx['pdl'] + aj, 2)}"])


def _ticket(pos: dict, p: Params, capital: float, atr: float) -> str:
    d, aj = pos["dir"], p.ajuste
    sp = p.spread(pos["entrada"])
    tp = (lambda a: a + sp) if d == -1 else (lambda a: a)
    ordens = [(pos["q1"], pos["a1"], "+1R"), (round(pos["qtd"] - pos["q1"], 2), pos["a2"], f"+{p.alvo_r:g}R")] \
        if pos["q1"] > 0 else [(pos["qtd"], pos["a2"], f"+{p.alvo_r:g}R")]
    l = [f"{'🟢' if d == 1 else '🔴'} ORDEM — Ouro (XAU/USD) · {pos['setup']} · "
         f"{pos['hora'].tz_convert(LX):%H:%M} Lisboa"]
    for n, (q, alvo, nota) in enumerate(ordens, 1):
        if len(ordens) > 1:
            l.append(f"Ordem {n}/{len(ordens)}")
        l += [f"- Tipo: Limite → {pt(pos['entrada'] + aj, 2)}",
              f"- Comprar/Vender: {'Comprar' if d == 1 else 'Vender'}",
              f"- Quantidade: {pt(q, 2)}",
              "- Duração: Ordem para o dia",
              f"- Realizar ganhos: {pt(tp(alvo) + aj, 2)}  ({nota})",
              f"- Stop Loss: {pt(pos['stop_ini'] + aj, 2)}"]
    l.append(f"Stop: {pt(pos['dist'], 2)} USD ({pt(pos['dist'] / atr, 2)} ATR) · risco ≈ {pt(pos['risco'], 0)} USD "
             f"({pt(100 * pos['risco'] / capital)}% de {pt(capital, 0)} USD)")
    if len(ordens) > 1:
        l.append(f"Quando a ordem 1 fechar, sobe o stop da ordem 2 para {pt(pos['entrada'] + aj, 2)}.")
    l.append("Confirma na app quanto vale 1 unidade do CFD de ouro antes de colocar (assumido: 1 USD por 1 USD de movimento).")
    return "\n".join(l)


# --------------------------------------------------------------------------- #
# Backtest, validação e relatório
# --------------------------------------------------------------------------- #
def backtest(df: pd.DataFrame, ctx: pd.DataFrame, p: Params, inicio=None, fim=None) -> pd.DataFrame:
    capital, todos = p.capital, []
    grupos = df.groupby("dia", sort=True)
    for dia_data, dia in grupos:
        if (inicio and dia_data < inicio) or (fim and dia_data > fim) or dia_data not in ctx.index:
            continue
        trades, _ = simular_dia(dia, ctx.loc[dia_data], p, capital, dia_completo=True)
        for t in trades:
            capital += t["resultado_usd"]
            t["capital"] = capital
        todos += trades
    return pd.DataFrame(todos)


def metricas(t: pd.DataFrame, capital_ini: float) -> dict:
    if t.empty:
        return {"trades": 0}
    r = t["resultado_R"]
    gan, per = t.loc[t.resultado_usd > 0, "resultado_usd"].sum(), -t.loc[t.resultado_usd < 0, "resultado_usd"].sum()
    eq = np.r_[capital_ini, t["capital"].to_numpy()]
    dd = ((eq - np.maximum.accumulate(eq)) / np.maximum.accumulate(eq)).min()
    return {"trades": len(t), "acerto_%": round(100 * (r > 0).mean(), 1),
            "ganho_medio_R": round(r[r > 0].mean(), 2) if (r > 0).any() else 0.0,
            "perda_media_R": round(r[r < 0].mean(), 2) if (r < 0).any() else 0.0,
            "R_medio": round(r.mean(), 3), "R_total": round(r.sum(), 1),
            "profit_factor": round(gan / per, 2) if per > 0 else float("inf"),
            "capital_final": round(eq[-1], 0), "retorno_%": round(100 * (eq[-1] / capital_ini - 1), 1),
            "drawdown_max_%": round(100 * dd, 1)}


def relatorio(t: pd.DataFrame, p: Params, titulo: str) -> str:
    m = metricas(t, p.capital)
    linhas = ["", "=" * 66, f" {titulo}", "=" * 66]
    if not m["trades"]:
        return "\n".join(linhas + ["Nenhum trade."])
    linhas += [f"Período: {t['data'].min()} a {t['data'].max()}",
               f"Trades: {m['trades']}  ·  acerto {m['acerto_%']}%  ·  ganho médio {m['ganho_medio_R']:+}R  ·  "
               f"perda média {m['perda_media_R']:+}R",
               f"R médio {m['R_medio']:+}  ·  R total {m['R_total']:+}  ·  profit factor {m['profit_factor']}",
               f"Capital {pt(p.capital, 0)} → {pt(m['capital_final'], 0)} USD ({m['retorno_%']:+}%)  ·  "
               f"drawdown máx. {m['drawdown_max_%']}%"]
    t = t.assign(ano=pd.to_datetime(t["data"]).dt.year)
    linhas += ["", "Por ano:", t.groupby("ano").agg(trades=("resultado_R", "size"),
                                                   acerto=("resultado_R", lambda x: round(100 * (x > 0).mean())),
                                                   R_total=("resultado_R", "sum"),
                                                   usd=("resultado_usd", "sum")).round(1).to_string()]
    linhas += ["", "Por setup e direção:",
               t.groupby(["setup", "direcao"]).resultado_R.agg(["size", "mean", "sum"]).round(3).to_string()]
    if m["trades"] < 30:
        linhas.append("AVISO: menos de 30 trades — a amostra não prova nada.")
    return "\n".join(linhas)


GRELHA = {"alvo_r": (1.5, 2.0, 3.0), "parcial": (True, False), "stop_modo": ("oposto", "meio"),
          "usar_vies": (True, False)}


def validar(df, ctx, base: Params, fim_is, inicio_is) -> tuple[Params, pd.DataFrame]:
    """Escolhe os parâmetros em 2015-2021 (dentro da amostra) e testa UMA vez no resto."""
    linhas = []
    for valores in itertools.product(*GRELHA.values()):
        p = replace(base, **dict(zip(GRELHA, valores)))
        t = backtest(df, ctx, p, inicio_is, fim_is)
        m = metricas(t, p.capital)
        linhas.append({**dict(zip(GRELHA, valores)), **{k: m.get(k) for k in ("trades", "acerto_%", "R_medio",
                                                                              "profit_factor", "retorno_%")}})
    tab = pd.DataFrame(linhas)
    elegiveis = tab[tab["trades"] >= 100]
    melhor = elegiveis.sort_values("R_medio", ascending=False).iloc[0]
    escolhido = replace(base, **{k: (bool(melhor[k]) if isinstance(GRELHA[k][0], bool) else melhor[k])
                                 for k in GRELHA})
    return escolhido, tab.sort_values("R_medio", ascending=False)


# --------------------------------------------------------------------------- #
# Ao vivo
# --------------------------------------------------------------------------- #
def ao_vivo(ticker: str, p: Params, notif: Notificador, atraso_s: int) -> None:
    vistos, primeira = set(), True
    print("Robô do ouro ligado. Ctrl+C para parar. As ordens são para colocares tu na app.")
    while True:
        agora = pd.Timestamp.now(tz="UTC")
        try:
            bruto = carregar_yahoo(ticker)
            bruto = bruto[bruto.index + pd.Timedelta(minutes=5) <= agora]
            df, ctx = preparar(bruto)
            hoje = agora.tz_convert(LX).date()
            dia = df[df["dia"] == hoje]
            if hoje in ctx.index and not dia.empty:
                _, eventos = simular_dia(dia, ctx.loc[hoje], p, p.capital)
                novos = [e for e in eventos if e.chave not in vistos]
                if primeira and novos:
                    novos = novos[-1:]
                for e in novos:
                    notif.enviar(e)
                vistos.update(e.chave for e in eventos)
                print(f"  {agora.tz_convert(LX):%H:%M} último fecho {pt(dia['close'].iloc[-1] + p.ajuste, 2)}",
                      flush=True)
            primeira = False
        except Exception as e:
            print(f"Erro (tento outra vez na próxima vela): {e}", file=sys.stderr)
        prox = pd.Timestamp.now(tz="UTC").floor("5min") + pd.Timedelta(minutes=5, seconds=atraso_s)
        relogio.sleep(max(5.0, (prox - pd.Timestamp.now(tz="UTC")).total_seconds()))


# --------------------------------------------------------------------------- #
# Linha de comandos
# --------------------------------------------------------------------------- #
def main() -> None:
    a = argparse.ArgumentParser(description="Robô de sinais e backtest do ouro (5 min).")
    fonte = a.add_mutually_exclusive_group(required=True)
    fonte.add_argument("--csv", help="CSV com velas de 5 min (ou 1 min)")
    fonte.add_argument("--yahoo", help="ticker do Yahoo para seguir ao vivo, ex.: GC=F")
    a.add_argument("--tz", default="UTC", help="fuso das datas sem fuso (Kaggle/MetaTrader: Europe/Athens)")
    modo = a.add_mutually_exclusive_group()
    modo.add_argument("--backtest", action="store_true")
    modo.add_argument("--validar", action="store_true", help="escolhe parâmetros dentro da amostra e testa fora")
    modo.add_argument("--replay", action="store_true")
    a.add_argument("--dia", help="dia do replay (AAAA-MM-DD)")
    a.add_argument("--inicio", default="2015-01-01")
    a.add_argument("--fim")
    a.add_argument("--fim-amostra", default="2021-12-31", help="último dia usado para escolher os parâmetros")
    a.add_argument("--capital", type=float, default=5000.0)
    a.add_argument("--risco", type=float, default=2.0, help="%% por trade")
    a.add_argument("--spread-pct", type=float, default=0.02, help="spread em %% do preço (padrão 0,02)")
    a.add_argument("--spread", type=float, help="spread fixo em USD (substitui --spread-pct)")
    a.add_argument("--alvo", type=float, default=2.0, help="alvo em R")
    a.add_argument("--sem-parcial", action="store_true", help="não fecha metade em +1R")
    a.add_argument("--sem-vies", action="store_true")
    a.add_argument("--stop", choices=("oposto", "meio"), default="oposto")
    a.add_argument("--setups", default="londres,ny")
    a.add_argument("--ajuste", type=float, default=0.0, help="USD a somar aos preços da fonte")
    a.add_argument("--registo", default="registo_ouro.csv")
    a.add_argument("--saida", default="trades_ouro.csv")
    a.add_argument("--atraso", type=int, default=20)
    x = a.parse_args()

    p = Params(capital=x.capital, risco_pct=x.risco / 100, spread_pct=x.spread_pct / 100,
               spread_fixo=x.spread, alvo_r=x.alvo, parcial=not x.sem_parcial, usar_vies=not x.sem_vies,
               stop_modo=x.stop, setups=tuple(s.strip() for s in x.setups.split(",") if s.strip()),
               ajuste=x.ajuste)
    notif = Notificador(x.registo)

    if x.yahoo:
        ao_vivo(x.yahoo, p, notif, x.atraso)
        return
    if not Path(x.csv).exists():
        sys.exit(f"Ficheiro não encontrado: {x.csv}")
    df, ctx = preparar(carregar_csv(x.csv, x.tz))
    inicio = pd.Timestamp(x.inicio).date() if x.inicio else None
    fim = pd.Timestamp(x.fim).date() if x.fim else None

    if x.replay:
        dias = sorted(df["dia"].unique())
        alvo = pd.Timestamp(x.dia).date() if x.dia else dias[-1]
        if alvo not in ctx.index:
            sys.exit(f"Sem dados para {alvo}.")
        _, eventos = simular_dia(df[df["dia"] == alvo], ctx.loc[alvo], p, p.capital, dia_completo=True)
        for e in eventos:
            notif.enviar(e)
        if not any(e.tipo == "sinal" for e in eventos):
            print("\nNenhum setup válido neste dia.")
        return

    if x.validar:
        fim_is = pd.Timestamp(x.fim_amostra).date()
        p_esc, tab = validar(df, ctx, p, fim_is, inicio)
        print(f"Grelha testada DENTRO da amostra ({inicio} a {fim_is}), ordenada por R médio:")
        print(tab.to_string(index=False))
        print(f"\nEscolhido: alvo {p_esc.alvo_r}R · parcial {p_esc.parcial} · stop {p_esc.stop_modo} · "
              f"filtro de tendência {p_esc.usar_vies}")
        t_is = backtest(df, ctx, p_esc, inicio, fim_is)
        print(relatorio(t_is, p_esc, "DENTRO DA AMOSTRA (usado para escolher)"))
        prox = fim_is + pd.Timedelta(days=1)
        t_oos = backtest(df, ctx, p_esc, prox, fim)
        print(relatorio(t_oos, p_esc, "FORA DA AMOSTRA (teste honesto, nunca usado para escolher)"))
        t_oos.to_csv(x.saida, index=False)
        return

    t = backtest(df, ctx, p, inicio, fim)
    print(relatorio(t, p, "BACKTEST OURO"))
    if not t.empty:
        t.to_csv(x.saida, index=False)
        print(f"\nTrades gravados em {x.saida}")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nRobô parado.")
