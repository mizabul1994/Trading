"""Testes do robô de sinais US100 (correr com: python -m pytest -q)."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import backtest_us100 as bt  # noqa: E402
import robo_us100 as robo  # noqa: E402

SEM_NOTICIAS = bt.carregar_noticias(None)


@pytest.fixture(scope="module")
def df_demo():
    return bt.preparar(bt.dados_demo(), bt.Config())


def _todos_eventos(df, cfg=None, regras=None):
    cfg = cfg or bt.Config()
    regras = regras or robo.Regras()
    out = []
    for _, dia in df.groupby("dia"):
        out += robo.analisar_dia(dia, cfg, regras, SEM_NOTICIAS, cfg.capital)
    return out


def test_formato_portugues():
    assert robo.pt(21050.5) == "21.050,5"
    assert robo.pt(1.3) == "1,3"
    assert robo.pt(5000, 0) == "5.000"


def test_deterministico_e_incremental(df_demo):
    """Ao vivo, o dia é reanalisado a cada vela: os eventos antigos não podem mudar."""
    cfg, regras = bt.Config(), robo.Regras()
    for _, dia in list(df_demo.groupby("dia"))[60:120]:
        completo = robo.analisar_dia(dia, cfg, regras, SEM_NOTICIAS, cfg.capital)
        parcial = robo.analisar_dia(dia.iloc[:40], cfg, regras, SEM_NOTICIAS, cfg.capital)
        assert [e.chave for e in parcial] == [e.chave for e in completo[:len(parcial)]]


def test_sinais_respeitam_as_regras(df_demo):
    cfg, regras = bt.Config(), robo.Regras()
    sinais = [e for e in _todos_eventos(df_demo, cfg, regras) if e.tipo == "sinal"]
    assert sinais, "os dados de demonstração deviam gerar pelo menos um sinal"
    for e in sinais:
        t = e.ts.time()
        assert regras.inicio_et <= t <= regras.fim_et          # 15:00-16:30 Lisboa
        dist = abs(e.dados["entrada"] - e.dados["stop"])
        assert cfg.stop_min - 0.1 <= dist <= cfg.stop_max + 0.1
        risco = (dist + cfg.spread) * e.dados["quantidade"]
        assert risco <= cfg.capital * cfg.risco_pct + 0.5      # nunca mais de 2% (preços arredondados a 0,1)
        assert "US Tech 100 NAS" in e.texto and "Stop Loss" in e.texto


def test_um_trade_de_cada_vez_e_paragem(df_demo):
    for _, dia in df_demo.groupby("dia"):
        evs = robo.analisar_dia(dia, bt.Config(), robo.Regras(), SEM_NOTICIAS, 5000.0)
        aberto, perdas = False, 0
        for e in evs:
            if e.tipo == "sinal":
                assert not aberto and perdas < 2
                aberto = True
            elif e.tipo == "saida":
                aberto = False
                perdas = perdas + 1 if e.dados["resultado_usd"] < 0 else 0


def test_tarde_e_ajuste(df_demo):
    base = [e for e in _todos_eventos(df_demo) if e.tipo == "sinal"]
    tarde = [e for e in _todos_eventos(df_demo, regras=robo.Regras(tarde=True)) if e.tipo == "sinal"]
    assert len(tarde) >= len(base)
    aj = [e for e in _todos_eventos(df_demo, regras=robo.Regras(ajuste=-55)) if e.tipo == "sinal"]
    assert [round(a.dados["entrada"] - b.dados["entrada"], 1) for a, b in zip(aj, base)] == [-55.0] * len(base)


def test_ticket_short_poe_tp_acima_do_alvo():
    cfg, regras = bt.Config(), robo.Regras()
    ts = pd.Timestamp("2026-12-04 10:15", tz=bt.NY)
    pos = {"setup": "VWAP", "dir": -1, "hora_entrada": ts, "entrada": 26250.0,
           "stop_ini": 26290.0, "alvo1": 26210.0, "alvo2": 26170.0, "qtd": 2.2,
           "qtd_parcial": 1.1, "risco_usd": 43.5 * 2.2}
    txt = robo.ticket(pos, regras, cfg, 5000.0)
    assert "Realizar ganhos: 26.214,0" in txt and "Realizar ganhos: 26.174,0" in txt
    assert txt.count("Quantidade: 1,1") == 2
    assert "Vender" in txt and "abaixo de 26.235,0" in txt


def test_noticias_bloqueiam(df_demo):
    sinais = [e for e in _todos_eventos(df_demo) if e.tipo == "sinal"]
    noticias = pd.DatetimeIndex([sinais[0].ts])
    dia = df_demo[df_demo["dia"] == sinais[0].ts.date()]
    evs = robo.analisar_dia(dia, bt.Config(), robo.Regras(), noticias, 5000.0)
    assert not any(e.tipo == "sinal" and e.ts == sinais[0].ts for e in evs)
    assert any("notícia" in e.texto for e in evs)
