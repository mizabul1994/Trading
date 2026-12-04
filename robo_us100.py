#!/usr/bin/env python3
"""
Robô de sinais para o Nasdaq 100 (CFD US Tech 100 do Banco BiG).

O robô segue o mercado em velas de 5 minutos e, quando aparece um dos três
setups (ORB, pullback ao VWAP, falso rompimento de PDH/PDL) dentro das regras,
envia o ticket da ordem já no formato da app (tipo, comprar/vender, quantidade,
realizar ganhos, stop loss), dividido em duas ordens. Depois acompanha o trade:
avisa em +1R para subir o stop para a entrada, no alvo 2, no stop e na paragem
diária.

A app CFD Trading do Banco BiG não tem API para ordens automáticas: o robô NÃO
coloca ordens. Quem carrega em "Colocar ordem" és tu.

A lógica dos sinais é a mesma do backtest_us100.py (importada de lá), com as
regras extra do plano de trading:
  - nada abre antes das 15:00 de Lisboa (30 min depois da abertura de NY);
  - hora limite para abrir: 16:30 (ou até 20:50 com --tarde);
  - sem entradas com velas de 5m de mais de 40 pts (abertura violenta);
  - sem entradas 15 min antes/depois de notícias de impacto alto (--noticias);
  - stop entre 25 e 60 pts, 2% de risco, alvos em 1R e 2R;
  - paragem com 2 perdas seguidas ou -4% no dia (contadas pelos trades seguidos
    pelo robô, assumindo que entraste em todos os sinais).

Exemplos:
  python robo_us100.py --demo --replay                    # ver o robô a trabalhar num dia sintético
  python robo_us100.py --csv dados/us100_5m.csv --replay --dia 2026-11-20
  python robo_us100.py --yahoo ^NDX                       # ao vivo (precisa de yfinance)
  python robo_us100.py --yahoo NQ=F --ajuste -55          # futuro NQ convertido para o CFD
  TELEGRAM_TOKEN=... TELEGRAM_CHAT_ID=... python robo_us100.py --yahoo ^NDX

Ferramenta de estudo: não é aconselhamento financeiro; confirma sempre os níveis na app.
"""

from __future__ import annotations

import argparse
import csv
import os
import re
import sys
import time as relogio
import urllib.parse
import urllib.request
from dataclasses import dataclass
from datetime import time
from pathlib import Path

import numpy as np
import pandas as pd

from backtest_us100 import (FIM_OR, LISBOA, NY, Config, _arredondar_qtd, _gerir, _sinal,
                            carregar_csv, carregar_diario, carregar_noticias, carregar_yahoo, dados_demo,
                            preparar)


# --------------------------------------------------------------------------- #
# Regras do robô (por cima da Config do backtest)
# --------------------------------------------------------------------------- #
@dataclass
class Regras:
    inicio_et: time = time(10, 0)      # 15:00 Lisboa: nada abre antes
    fim_et: time = time(11, 30)        # 16:30 Lisboa: hora limite para abrir
    tarde: bool = False                # também a power hour 14:30-15:50 ET (19:30-20:50 Lisboa)
    amplitude_max: float = 40.0        # vela de 5m acima disto = mercado violento, não entra
    desvio_max: float = 15.0           # não entrar se o preço já andou mais do que isto
    folga_tp_short: float = 4.0        # Realizar ganhos dos shorts X pts acima do alvo (spread)
    ajuste: float = 0.0                # pts a somar aos preços da fonte para chegar ao CFD

    def na_janela(self, t: time) -> bool:
        """t = hora de FECHO da vela de sinal (hora de NY)."""
        if self.inicio_et <= t <= self.fim_et:
            return True
        return self.tarde and time(14, 30) <= t <= time(15, 50)


@dataclass
class Evento:
    ts: pd.Timestamp                  # hora (fecho da vela) em NY
    tipo: str                         # niveis | sinal | fora_regras | alvo1 | saida | paragem
    texto: str
    dados: dict

    @property
    def chave(self) -> str:
        return f"{self.ts.isoformat()}|{self.tipo}|{self.dados.get('setup', '')}"


# --------------------------------------------------------------------------- #
# Formatação (números à portuguesa: 21.050,5)
# --------------------------------------------------------------------------- #
def pt(x: float, casas: int = 1) -> str:
    s = f"{x:,.{casas}f}"
    return s.replace(",", "§").replace(".", ",").replace("§", ".")


def hora_lx(ts: pd.Timestamp) -> str:
    return ts.tz_convert(LISBOA).strftime("%H:%M")


def ticket(pos: dict, regras: Regras, cfg: Config, capital: float) -> str:
    """Ordem no formato da janela de negociação da app (US Tech 100 NAS)."""
    d = pos["dir"]
    aj = regras.ajuste
    entrada = pos["entrada"] + aj
    stop = pos["stop_ini"] + aj
    a1, a2 = pos["alvo1"] + aj, pos["alvo2"] + aj
    tp = (lambda a: a + regras.folga_tp_short) if d == -1 else (lambda a: a)
    lado = "Comprar" if d == 1 else "Vender"
    cor = "🟢" if d == 1 else "🔴"
    dist = abs(pos["entrada"] - pos["stop_ini"])

    q_total = pos["qtd"]
    q1 = pos["qtd_parcial"]
    ordens = [(q1, a1, "alvo 1, +1R"), (round(q_total - q1, 1), a2, "alvo 2, +2R")] if q1 > 0 \
        else [(q_total, a2, "alvo 2, +2R")]

    l = [f"{cor} ORDEM — US Tech 100 NAS · {pos['setup']} · {hora_lx(pos['hora_entrada'])} Lisboa"]
    for n, (q, alvo, nota) in enumerate(ordens, 1):
        if len(ordens) > 1:
            l.append(f"Ordem {n}/{len(ordens)}")
        l += [f"- Tipo: Limite → {pt(entrada)}",
              f"- Comprar/Vender: {lado}",
              f"- Quantidade: {pt(q)}",
              "- Duração: Ordem para o dia",
              f"- Realizar ganhos: {pt(tp(alvo))}  ({nota})",
              f"- Stop Loss: {pt(stop)}"]
    risco = pos["risco_usd"]
    ganho = sum(q * abs(alvo - entrada) for q, alvo, _ in ordens) - cfg.spread * q_total
    l.append(f"Stop: {pt(dist, 0)} pts · risco total ≈ {pt(risco, 0)} USD "
             f"({pt(100 * risco / capital)}% de {pt(capital, 0)} USD) · ganho possível ≈ {pt(ganho, 0)} USD")
    if len(ordens) > 1:
        l.append(f"Quando a ordem 1 fechar em {pt(a1)} (+1R), sobe o stop da ordem 2 para {pt(entrada)}.")
    lim = entrada + d * regras.desvio_max
    l.append(f"Não entrar se o preço já estiver {'acima' if d == 1 else 'abaixo'} de {pt(lim)} "
             f"(mais de {pt(regras.desvio_max, 0)} pts desde o sinal). Nunca alargar o stop.")
    return "\n".join(l)


# --------------------------------------------------------------------------- #
# Análise de um dia, vela a vela (a mesma no replay e ao vivo)
# --------------------------------------------------------------------------- #
def analisar_dia(dia: pd.DataFrame, cfg: Config, regras: Regras, noticias: pd.DatetimeIndex,
                 capital: float) -> list[Evento]:
    """Percorre as velas FECHADAS do dia e devolve os eventos por ordem.
    É determinístico: correr outra vez com mais velas dá os mesmos eventos + os novos."""
    eventos: list[Evento] = []
    if dia.empty:
        return eventos
    aj = regras.ajuste
    vies = dia["vies"].iloc[0]
    vies = 0 if pd.isna(vies) else int(vies)
    margem = pd.Timedelta(minutes=cfg.margem_noticias_min)
    trades: list[dict] = []
    capital_inicio = capital
    perdas_seguidas, parado, pos = 0, False, None
    bloqueados: dict = {}
    estado = {"orb_feito": False, "falso_pdh": False, "falso_pdl": False,
              "or_alto": None, "or_baixo": None, "or_meio": None,
              "max_dia": -np.inf, "min_dia": np.inf}

    for i in range(len(dia)):
        vela = dia.iloc[i]
        ts = dia.index[i]
        fecho_vela = ts + pd.Timedelta(minutes=5)
        t = ts.time()

        # ---- acompanhar o trade aberto ----
        if pos is not None:
            antes = pos["parcial_feita"]
            pos = _gerir(pos, vela, fecho_vela, t, trades, cfg)
            if pos is not None and pos["parcial_feita"] and not antes:
                eventos.append(Evento(fecho_vela, "alvo1",
                                      f"✅ +1R atingido ({pt(pos['alvo1'] + aj)}): a ordem 1 fechou. "
                                      f"Sobe o stop da ordem 2 para a entrada {pt(pos['entrada'] + aj)}.",
                                      {"setup": pos["setup"]}))
            if pos is None:
                tr = trades[-1]
                capital += tr["resultado_usd"]
                perdas_seguidas = perdas_seguidas + 1 if tr["resultado_usd"] < 0 else 0
                emoji = "💰" if tr["resultado_usd"] > 0 else ("➖" if tr["resultado_usd"] == 0 else "❌")
                eventos.append(Evento(fecho_vela, "saida",
                                      f"{emoji} {tr['setup']} fechado — {tr['motivo_saida']} a "
                                      f"{pt(tr['preco_saida'] + aj)}: {tr['resultado_usd']:+.0f} USD "
                                      f"({'+' if tr['resultado_R'] >= 0 else ''}{pt(tr['resultado_R'], 2)}R). Resultado do dia: "
                                      f"{capital - capital_inicio:+.0f} USD.",
                                      {**tr, "setup": tr["setup"]}))
                if (perdas_seguidas >= cfg.perdas_seguidas_max or
                        capital - capital_inicio <= -cfg.perda_diaria_max * capital_inicio):
                    parado = True
                    eventos.append(Evento(fecho_vela, "paragem",
                                          "🛑 Limite diário atingido (2 perdas seguidas ou −4%). "
                                          "Hoje não há mais trades.", {}))

        estado["max_dia"] = max(estado["max_dia"], vela.high)
        estado["min_dia"] = min(estado["min_dia"], vela.low)
        if t == time(9, 40):                         # opening range de 15 min completo
            orr = dia[dia.index.time < FIM_OR]
            estado["or_alto"], estado["or_baixo"] = orr["high"].max(), orr["low"].min()
            estado["or_meio"] = (estado["or_alto"] + estado["or_baixo"]) / 2
            eventos.append(Evento(fecho_vela, "niveis", _texto_niveis(dia, i, estado, vies, regras), {}))

        if pos is not None or parado or i == 0 or t < FIM_OR:
            continue
        sinal = _sinal(dia, i, cfg, estado, vies)
        if sinal is None:
            continue

        # ---- o sinal existe: verificar as regras ----
        entrada = vela.close
        dist = (entrada - sinal["stop"]) * sinal["dir"]
        recentes = dia.iloc[max(0, i - 2):i + 1]
        amplitude = (recentes["high"] - recentes["low"]).max()
        motivo = None
        if not regras.na_janela(fecho_vela.time()):
            motivo = ("antes das 15:00 de Lisboa (30 min após a abertura)"
                      if fecho_vela.time() < regras.inicio_et else "fora do horário para abrir trades")
        elif len(noticias) and (abs(noticias - fecho_vela) <= margem).any():
            motivo = "15 min antes/depois de notícia de impacto alto"
        elif amplitude > regras.amplitude_max:
            motivo = f"velas de {amplitude:.0f} pts (> {regras.amplitude_max:.0f}): mercado violento"
        elif not (cfg.stop_min <= dist <= cfg.stop_max):
            motivo = f"stop de {dist:.0f} pts fora de {cfg.stop_min:.0f}–{cfg.stop_max:.0f}"

        base = {"setup": sinal["setup"], "direcao": "Comprar" if sinal["dir"] == 1 else "Vender",
                "entrada": round(entrada + aj, 1), "stop": round(sinal["stop"] + aj, 1)}
        if motivo:
            # o mesmo sinal bloqueado repete-se vela após vela: regista só 1 por 30 min
            chave = (sinal["setup"], sinal["dir"], motivo.split(" (")[0][:12])
            ultimo = bloqueados.get(chave)
            bloqueados[chave] = fecho_vela
            if ultimo is not None and fecho_vela - ultimo < pd.Timedelta(minutes=30):
                continue
            eventos.append(Evento(fecho_vela, "fora_regras",
                                  f"⚪ Sinal {sinal['setup']} ({base['direcao']} a {pt(base['entrada'])}) "
                                  f"ignorado: {motivo}.", {**base, "motivo": motivo}))
            continue

        risco_usd = capital * cfg.risco_pct
        qtd = _arredondar_qtd(risco_usd / (dist + cfg.spread), cfg.qtd_passo)
        if qtd < cfg.qtd_passo:
            eventos.append(Evento(fecho_vela, "fora_regras",
                                  f"⚪ Sinal {sinal['setup']} ignorado: capital insuficiente para 0,1 unidades.",
                                  {**base, "motivo": "quantidade < 0,1"}))
            continue
        metade = round(_arredondar_qtd(qtd / 2, cfg.qtd_passo), 1)
        pos = {"dia": ts.date(), "setup": sinal["setup"], "dir": sinal["dir"],
               "hora_entrada": fecho_vela, "entrada": entrada,
               "stop_ini": sinal["stop"], "stop": sinal["stop"],
               "alvo1": entrada + sinal["dir"] * dist * cfg.alvo1_r,
               "alvo2": entrada + sinal["dir"] * dist * cfg.alvo2_r,
               "qtd": round(qtd, 1), "qtd_aberta": round(qtd, 1),
               "qtd_parcial": metade if metade >= cfg.qtd_passo and qtd - metade >= cfg.qtd_passo else 0.0,
               "parcial_feita": False, "realizado": 0.0, "risco_usd": (dist + cfg.spread) * qtd}
        eventos.append(Evento(fecho_vela, "sinal", ticket(pos, regras, cfg, capital),
                              {**base, "alvo1": round(pos["alvo1"] + aj, 1),
                               "alvo2": round(pos["alvo2"] + aj, 1), "quantidade": pos["qtd"]}))
    return eventos


def _texto_niveis(dia: pd.DataFrame, i: int, estado: dict, vies: int, regras: Regras) -> str:
    v = dia.iloc[i]
    aj = regras.ajuste
    nome = {1: "LONG (diário acima das médias 20/50)", -1: "SHORT (diário abaixo das médias 20/50)",
            0: "NEUTRO (só falsos rompimentos)"}[vies]
    l = [f"📊 US100 — {dia.index[i].tz_convert(LISBOA):%d/%m/%Y} · níveis do dia",
         f"Viés: {nome}"]
    if not pd.isna(v.pdh):
        l.append(f"PDH {pt(v.pdh + aj)} · PDL {pt(v.pdl + aj)}")
    l.append(f"Opening range 15 min: {pt(estado['or_alto'] + aj)} / {pt(estado['or_baixo'] + aj)} "
             f"(meio {pt(estado['or_meio'] + aj)}) · VWAP {pt(v.vwap + aj)}")
    l.append(f"Trades só entre {_lx(regras.inicio_et, dia)} e {_lx(regras.fim_et, dia)} de Lisboa"
             + (" e na power hour." if regras.tarde else "."))
    return "\n".join(l)


def _lx(t_et: time, dia: pd.DataFrame) -> str:
    d = dia.index[0].tz_convert(NY).normalize()
    return (d + pd.Timedelta(hours=t_et.hour, minutes=t_et.minute)).tz_convert(LISBOA).strftime("%H:%M")


# --------------------------------------------------------------------------- #
# Saídas: ecrã, Telegram e registo em CSV
# --------------------------------------------------------------------------- #
class Notificador:
    CAMPOS = ["data", "hora_lisboa", "tipo", "setup", "direcao", "entrada", "stop", "alvo1",
              "alvo2", "quantidade", "resultado_usd", "resultado_R", "nota"]

    def __init__(self, registo: str | None, telegram: bool = True):
        self.registo = registo
        self.token = os.environ.get("TELEGRAM_TOKEN") if telegram else None
        self.chat = os.environ.get("TELEGRAM_CHAT_ID") if telegram else None

    def enviar(self, ev: Evento) -> None:
        print(f"\n[{hora_lx(ev.ts)}] {ev.texto}", flush=True)
        # sinais fora das regras ficam no ecrã e no registo, mas não vão para o telemóvel
        if self.token and self.chat and ev.tipo != "fora_regras":
            self._telegram(ev.texto)
        if self.registo and ev.tipo in ("sinal", "fora_regras", "saida"):
            self._registar(ev)

    def _telegram(self, texto: str) -> None:
        dados = urllib.parse.urlencode({"chat_id": self.chat, "text": texto}).encode()
        try:
            urllib.request.urlopen(f"https://api.telegram.org/bot{self.token}/sendMessage",
                                   data=dados, timeout=10)
        except Exception as e:  # não deixar uma falha de rede parar o robô
            print(f"(Telegram falhou: {e})", file=sys.stderr)

    def _registar(self, ev: Evento) -> None:
        novo = not Path(self.registo).exists()
        lx = ev.ts.tz_convert(LISBOA)
        d = ev.dados
        linha = {"data": lx.strftime("%Y-%m-%d"), "hora_lisboa": lx.strftime("%H:%M"),
                 "tipo": {"sinal": "Simulado (sinal)", "fora_regras": "Fora das regras",
                          "saida": "Saída"}[ev.tipo],
                 "setup": d.get("setup"), "direcao": d.get("direcao"),
                 "entrada": d.get("entrada"), "stop": d.get("stop"), "alvo1": d.get("alvo1"),
                 "alvo2": d.get("alvo2"), "quantidade": d.get("quantidade"),
                 "resultado_usd": d.get("resultado_usd"), "resultado_R": d.get("resultado_R"),
                 "nota": d.get("motivo") or d.get("motivo_saida") or ""}
        with open(self.registo, "a", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=self.CAMPOS)
            if novo:
                w.writeheader()
            w.writerow(linha)


# --------------------------------------------------------------------------- #
# Modos: replay (dados históricos) e ao vivo
# --------------------------------------------------------------------------- #
def replay(bruto: pd.DataFrame, dia_txt: str | None, cfg: Config, regras: Regras,
           noticias: pd.DatetimeIndex, notif: Notificador, diario=None,
           todos: bool = False) -> list[Evento]:
    df = preparar(bruto, cfg, diario)
    if df.empty:
        sys.exit("Não há velas no horário de Nova Iorque (09:30-16:00 ET). Confirma o --tz.")
    dias = sorted(df["dia"].unique())
    if todos:
        escolhidos = dias
    else:
        alvo = pd.Timestamp(dia_txt).date() if dia_txt else dias[-1]
        if alvo not in dias:
            sys.exit(f"Não há dados para {alvo}. Dias disponíveis: {dias[0]} a {dias[-1]}.")
        escolhidos = [alvo]
    capital, eventos = cfg.capital, []
    for alvo in escolhidos:
        print(f"\n========== Replay de {alvo} (velas de 5 min, hora de Lisboa) · "
              f"capital {pt(capital, 0)} USD ==========")
        evs = analisar_dia(df[df["dia"] == alvo], cfg, regras, noticias, capital)
        for ev in evs:
            notif.enviar(ev)
        if not any(e.tipo == "sinal" for e in evs):
            print("\nNenhum setup válido neste dia. Não operar também é uma decisão.")
        capital += sum(e.dados["resultado_usd"] for e in evs if e.tipo == "saida")
        eventos += evs
    if todos:
        _resumo(eventos, cfg.capital, capital)
    return eventos


def _resumo(eventos: list[Evento], cap_ini: float, cap_fim: float) -> None:
    saidas = [e.dados for e in eventos if e.tipo == "saida"]
    fora = [e for e in eventos if e.tipo == "fora_regras"]
    print("\n" + "=" * 60 + "\n RESUMO DO REPLAY\n" + "=" * 60)
    print(f"Sinais válidos (ordens enviadas): {len(saidas)}   |   sinais fora das regras: {len(fora)}")
    if saidas:
        r = [s["resultado_R"] for s in saidas]
        print(f"Ganhos: {sum(x > 0 for x in r)} · perdas: {sum(x < 0 for x in r)} · "
              f"R total {sum(r):+.2f} · resultado {cap_fim - cap_ini:+.0f} USD "
              f"({cap_fim / cap_ini - 1:+.1%})")
        for s in saidas:
            print(f"  {s['data']} {s['hora_entrada_lisboa']} {s['setup']:<10} {s['direcao']:<8} "
                  f"→ {s['motivo_saida']:<16} {s['resultado_usd']:+8.0f} USD ({s['resultado_R']:+.2f}R)")
    motivos = pd.Series([re.sub(r"\d+ pts", "X pts", e.dados.get("motivo", "").split(" (")[0].split(":")[0])
                         for e in fora])
    if len(motivos):
        print("Porque é que os outros sinais ficaram de fora:")
        print(motivos.value_counts().to_string())
    if len(saidas) < 30:
        print("AVISO: menos de 30 trades — a amostra é pequena e não prova nada.")


def ao_vivo(carregar, cfg: Config, regras: Regras, noticias: pd.DatetimeIndex,
            notif: Notificador, atraso_s: int, uma_vez: bool) -> None:
    vistos: set[str] = set()
    primeira = True
    print("Robô US100 ligado. Ctrl+C para parar. As ordens são para colocares tu na app.")
    while True:
        agora = pd.Timestamp.now(tz=NY)
        try:
            bruto = carregar()
            bruto = bruto[bruto.index + pd.Timedelta(minutes=5) <= agora]   # só velas fechadas
            df = preparar(bruto, cfg)
            hoje = df[df["dia"] == agora.date()]
            eventos = analisar_dia(hoje, cfg, regras, noticias, cfg.capital)
            novos = [e for e in eventos if e.chave not in vistos]
            if primeira and novos:
                print(f"(Já houve {len(novos)} evento(s) hoje antes de ligar; mostro só o último.)")
                novos = novos[-1:]
            for ev in novos:
                notif.enviar(ev)
            vistos.update(e.chave for e in eventos)
            primeira = False
            if not hoje.empty:
                u = hoje.iloc[-1]
                print(f"  {hora_lx(hoje.index[-1] + pd.Timedelta(minutes=5))} "
                      f"último fecho {pt(u.close + regras.ajuste)} · VWAP {pt(u.vwap + regras.ajuste)}",
                      flush=True)
        except SystemExit as e:
            print(f"Erro nos dados: {e}", file=sys.stderr)
        except Exception as e:
            print(f"Erro (tento outra vez na próxima vela): {e}", file=sys.stderr)

        if uma_vez:
            return
        relogio.sleep(_segundos_ate_proxima_vela(atraso_s))


def _segundos_ate_proxima_vela(atraso_s: int) -> float:
    agora = pd.Timestamp.now(tz=NY)
    t = agora.time()
    if agora.dayofweek >= 5 or t >= time(16, 5) or t < time(9, 30):
        return 600                                    # fora de sessão: verifica de 10 em 10 min
    prox = agora.floor("5min") + pd.Timedelta(minutes=5, seconds=atraso_s)
    return max(5.0, (prox - agora).total_seconds())


# --------------------------------------------------------------------------- #
# Linha de comandos
# --------------------------------------------------------------------------- #
def main() -> None:
    p = argparse.ArgumentParser(description="Robô de sinais US100: ORB, VWAP e falso rompimento (5 min).")
    fonte = p.add_mutually_exclusive_group(required=True)
    fonte.add_argument("--yahoo", help="ticker do Yahoo para seguir ao vivo, ex.: ^NDX ou NQ=F")
    fonte.add_argument("--csv", help="CSV com velas de 5 min (ou 1 min) para --replay")
    fonte.add_argument("--demo", action="store_true", help="dados sintéticos para testar")
    p.add_argument("--replay", action="store_true", help="corre um dia histórico vela a vela")
    p.add_argument("--dia", help="dia do replay (AAAA-MM-DD); por defeito o último")
    p.add_argument("--todos", action="store_true", help="replay de todos os dias do ficheiro, com resumo")
    p.add_argument("--diario", help="CSV de velas diárias para as médias 20/50 e o PDH/PDL (opcional)")
    p.add_argument("--tz", default="UTC", help="fuso das datas do CSV sem fuso (padrão: UTC)")
    p.add_argument("--capital", type=float, default=5000.0, help="capital em USD (padrão: 5000)")
    p.add_argument("--risco", type=float, default=2.0, help="risco por trade em %% (padrão: 2)")
    p.add_argument("--spread", type=float, default=3.5, help="spread em pontos (padrão: 3,5)")
    p.add_argument("--setups", default="orb,vwap,falso", help="lista: orb,vwap,falso")
    p.add_argument("--sem-vies", action="store_true", help="ignora o viés das médias 20/50 do diário")
    p.add_argument("--tarde", action="store_true", help="também abre trades na power hour (19:30-20:50)")
    p.add_argument("--amplitude-max", type=float, default=40.0, help="vela de 5m máxima em pts (padrão: 40)")
    p.add_argument("--ajuste", type=float, default=0.0,
                   help="pts a somar aos preços da fonte para chegar ao CFD (ex.: NQ=F → -55)")
    p.add_argument("--noticias", help="CSV com datas/horas (Lisboa) de notícias de impacto alto")
    p.add_argument("--registo", default="registo_robo.csv", help="CSV onde ficam os sinais e saídas")
    p.add_argument("--atraso", type=int, default=20, help="segundos após o fecho da vela antes de ler (padrão: 20)")
    p.add_argument("--uma-vez", action="store_true", help="ao vivo: verifica uma vez e sai")
    a = p.parse_args()

    if a.risco > 2.0:
        print("Atenção: o plano é arriscar 2% por trade. Mais do que isso aumenta muito o risco de ruína.")
    cfg = Config(capital=a.capital, risco_pct=a.risco / 100, spread=a.spread,
                 setups=tuple(s.strip().lower() for s in a.setups.split(",") if s.strip()),
                 usar_vies=not a.sem_vies)
    regras = Regras(tarde=a.tarde, amplitude_max=a.amplitude_max, ajuste=a.ajuste)
    noticias = carregar_noticias(a.noticias)
    notif = Notificador(a.registo)

    if a.yahoo and not a.replay:
        ao_vivo(lambda: carregar_yahoo(a.yahoo), cfg, regras, noticias, notif, a.atraso, a.uma_vez)
        return
    if a.demo:
        print("A usar dados SINTÉTICOS (--demo): servem só para ver o robô a funcionar.")
        bruto = dados_demo()
    elif a.yahoo:
        bruto = carregar_yahoo(a.yahoo)
    else:
        if not Path(a.csv).exists():
            sys.exit(f"Ficheiro não encontrado: {a.csv}")
        bruto = carregar_csv(a.csv, a.tz)
    replay(bruto, a.dia, cfg, regras, noticias, notif, carregar_diario(a.diario), a.todos)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nRobô parado.")
