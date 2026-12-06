"""Testes do robô do ouro (correr com: python -m pytest -q)."""

import sys
from datetime import time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import robo_ouro as ro  # noqa: E402


def _dados_sinteticos(dias=140, semente=3) -> pd.DataFrame:
    """Ouro sintético, 24h por dia em velas de 5 min (UTC)."""
    rng = np.random.default_rng(semente)
    idx = pd.date_range("2025-01-01", periods=dias * 288, freq="5min", tz="UTC")
    idx = idx[idx.dayofweek < 5]
    ret = rng.normal(0.00001, 0.0009, len(idx))
    c = 2600 * np.cumprod(1 + ret)
    o = np.r_[2600, c[:-1]]
    amp = np.abs(rng.normal(0, 0.0005, len(idx))) * c
    return pd.DataFrame({"open": o, "high": np.maximum(o, c) + amp, "low": np.minimum(o, c) - amp,
                         "close": c, "volume": 1.0}, index=idx)


@pytest.fixture(scope="module")
def dados():
    return ro.preparar(_dados_sinteticos())


def _dias(df, ctx):
    for d, dia in df.groupby("dia"):
        if d in ctx.index and not pd.isna(ctx.loc[d, "atr"]):
            yield d, dia, ctx.loc[d]


def test_sem_olhar_para_o_futuro(dados):
    """Ao vivo o dia é reanalisado a cada vela: os eventos já emitidos não podem mudar."""
    df, ctx = dados
    p = ro.Params(usar_vies=False)
    for _, dia, c in list(_dias(df, ctx))[60:90]:
        _, completo = ro.simular_dia(dia, c, p, 5000.0)
        for corte in (100, 150, 200):
            _, parcial = ro.simular_dia(dia.iloc[:corte], c, p, 5000.0)
            assert [e.chave for e in parcial] == [e.chave for e in completo[:len(parcial)]]


def test_regras_de_entrada_e_risco(dados):
    df, ctx = dados
    p = ro.Params(usar_vies=False)
    t = ro.backtest(df, ctx, p)
    assert len(t) > 20
    for _, tr in t.iterrows():
        h = pd.Timestamp(f"2000-01-01 {tr['hora_entrada_lisboa']}").time()
        if tr["setup"] == "LONDRES":
            assert time(8, 0) < h <= time(11, 0)
        assert tr["resultado_R"] >= -1.0001           # nunca perde mais do que o risco
        assert p.stop_min_atr - 1e-9 <= tr["stop_atr"] <= p.stop_max_atr + 1e-9


def test_um_trade_de_cada_vez_e_paragem(dados):
    df, ctx = dados
    for _, dia, c in _dias(df, ctx):
        trades, eventos = ro.simular_dia(dia, c, ro.Params(usar_vies=False), 5000.0, dia_completo=True)
        aberto, perdas = False, 0
        for e in eventos:
            if e.tipo == "sinal":
                assert not aberto and perdas < 2
                aberto = True
            elif e.tipo == "saida":
                aberto = False
                perdas = perdas + 1 if e.dados["resultado_usd"] < 0 else 0
        assert not aberto                               # tudo fechado no fim do dia


def test_ticket_e_spread():
    p = ro.Params()
    assert p.spread(4000) == pytest.approx(0.8)
    assert ro.Params(spread_fixo=0.35).spread(4000) == 0.35
    pos = {"dir": -1, "setup": "LONDRES", "hora": pd.Timestamp("2026-01-05 08:15", tz="UTC"),
           "entrada": 4000.0, "stop_ini": 4030.0, "dist": 30.0, "a1": 3970.0, "a2": 3940.0,
           "qtd": 3.2, "q1": 1.6, "risco": 98.6}
    txt = ro._ticket(pos, p, 5000.0, 60.0)
    assert "Vender" in txt and "Realizar ganhos: 3.940,80" in txt   # short: TP acima do alvo (spread)
    assert txt.count("Quantidade: 1,60") == 2
