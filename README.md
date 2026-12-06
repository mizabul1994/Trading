# Trading
Trading diário

## Backtest US100 (`backtest_us100.py`)

Testa em dados históricos de 5 minutos os três setups de day trading no CFD US100 (US Tech 100 do Banco BiG):

| Setup | Sinal | Stop |
|---|---|---|
| **ORB** | 1.º fecho de vela de 5m fora do opening range dos primeiros 15 min, a favor do viés | Meio do range |
| **VWAP** | Em dia de tendência, a vela toca no VWAP/EMA20 e fecha a rejeitar | Além do último fundo/topo (6 velas) |
| **Falso rompimento** | Passa o PDH/PDL e fecha de volta para dentro, com vela de rejeição | Além do extremo do dia |

**Regras aplicadas**
- Viés do dia: fecho de ontem acima da SMA20 e a SMA20 acima da SMA50 no diário = long (ao contrário = short; misto = só falsos rompimentos).
- Risco de 2% por trade, com quantidade = risco USD ÷ (pontos de stop + spread) e 1 unidade = 1 USD/ponto.
- Stops só entre 25 e 60 pontos.
- Metade da posição fecha em +1R e o stop do resto sobe para a entrada; o resto fecha em +2R.
- Paragem diária com 2 perdas seguidas ou −4%.
- Entradas só entre 14:30 e 16:30 e entre 19:30 e 21:00 (Lisboa). Tudo fecha antes do fecho de NY.
- O spread (3,5 pts por defeito) é descontado em cada trade.
- Opcional: sem entradas 15 min antes/depois de notícias de impacto alto (`--noticias`).
- Quando o stop e o alvo calham na mesma vela, conta como stop (cenário conservador).

### Instalar
```bash
pip install -r requirements.txt
```

### Usar
```bash
# Testar o script com dados sintéticos
python backtest_us100.py --demo --grafico

# Com um CSV teu (datas em UTC)
python backtest_us100.py --csv dados/us100_5m.csv --tz UTC --grafico

# Últimos 60 dias do Nasdaq 100 pelo Yahoo (precisa de yfinance)
python backtest_us100.py --yahoo ^NDX

# Só alguns setups, outro capital, sem filtro de viés
python backtest_us100.py --csv dados.csv --capital 5000 --setups orb,falso --sem-vies
```

### Onde arranjar dados
- **Kaggle** (grátis, quase 9 anos de velas de 5 min do CFD NAS100, nov. 2016 – out. 2025):
  ```python
  import kagglehub
  path = kagglehub.dataset_download("novandraanugrah/nasdaq-100-nas100-historical-price-data")
  ```
  O ficheiro `5m_data.csv` está na hora do servidor MetaTrader (GMT+2/+3, a abertura de NY cai às 16:30), por isso usa `--tz Europe/Athens`:
  ```bash
  python backtest_us100.py --csv <path>/5m_data.csv --tz Europe/Athens --grafico
  python robo_us100.py --csv <path>/5m_data.csv --tz Europe/Athens --replay --todos
  ```
- **Dukascopy** (grátis): Historical Data Feed → instrumento *USA 100 Tech Index* (USATECHIDXUSD), velas de 1 ou 5 min, em formato CSV e hora GMT. O script lê esse formato diretamente; se os dados vierem em 1 min, converte-os para 5 min.
- **TradingView**: exportar os dados do gráfico (*Export chart data*); a coluna `time` em unix é lida automaticamente.
- Qualquer CSV com colunas de data/hora, open, high, low, close e, se houver, volume. Se as datas não tiverem fuso, indica-o com `--tz` (ex.: `--tz Europe/Lisbon`).

Ficheiro de notícias (`--noticias`): um CSV com uma coluna de datas/horas de Lisboa, por exemplo:
```
data
2026-12-10 13:30
2026-12-16 19:00
```

### Resultados
- No ecrã: trades, taxa de acerto, R médio, profit factor, drawdown máximo e números por setup e por direção.
- `trades_backtest.csv`: cada trade com a entrada, o stop, os alvos, a quantidade, a saída e o resultado em USD e em R.
- `curva_capital.png`: a curva de capital (com `--grafico`).

> Ferramenta de estudo. Os resultados passados não garantem resultados futuros, e com menos de 30 trades a amostra não prova nada.

## Robô de sinais US100 (`robo_us100.py`)

Segue o Nasdaq 100 em velas de 5 minutos e, quando aparece um setup válido (ORB, pullback ao VWAP ou falso rompimento de PDH/PDL), envia o **ticket da ordem no formato da app** ("US Tech 100 NAS"): tipo, comprar/vender, quantidade, realizar ganhos e stop loss, já dividido em duas ordens (alvo 1 em +1R e alvo 2 em +2R). Depois acompanha o trade e avisa:

- 📊 níveis do dia quando o opening range fecha (viés, PDH/PDL, range, VWAP);
- 🟢/🔴 ordem a colocar;
- ✅ +1R atingido → subir o stop da ordem 2 para a entrada;
- 💰/❌ saída (alvo 2, stop, stop na entrada ou fecho do dia);
- 🛑 limite diário (2 perdas seguidas ou −4%);
- ⚪ sinais "fora das regras" (ficam no ecrã e no registo, não vão para o telemóvel).

> O Banco BiG não tem API para ordens automáticas: **o robô não coloca ordens**. Envia-te o plano e és tu que carregas em "Colocar ordem" na app.

**Regras (além das do backtest)**
- Nada abre antes das 15:00 de Lisboa (30 min depois da abertura de NY) nem depois das 16:30 (`--tarde` junta a power hour, 19:30–20:50).
- Sem entradas se alguma das últimas 3 velas de 5m tiver mais de 40 pts (`--amplitude-max`).
- Sem entradas 15 min antes/depois de notícias de impacto alto (`--noticias`).
- Nos shorts, o Realizar ganhos fica 4 pts acima do alvo (a ordem de fecho é uma compra ao preço mais alto).
- O ticket diz até onde ainda se pode entrar (15 pts desde o sinal); mais longe, não entrar.
- As perdas seguidas e o −4% contam os trades que o robô segue, assumindo que entraste em todos os sinais.

### Usar
```bash
pip install -r requirements.txt yfinance

# Ver o robô a trabalhar num dia sintético
python robo_us100.py --demo --replay

# Rever um dia real a partir de um CSV (Dukascopy, TradingView...)
python robo_us100.py --csv dados/us100_5m.csv --tz UTC --replay --dia 2026-11-20

# Todos os dias do ficheiro, com resumo; --diario junta velas diárias para o viés 20/50
python robo_us100.py --csv dados/nq_5m.csv --diario dados/nq_diario.csv --replay --todos --ajuste -55

# Ao vivo: liga antes das 14:30 e deixa a correr
python robo_us100.py --yahoo ^NDX --capital 5000 --noticias noticias.csv

# Com o futuro NQ (dá dados fora de horas), convertido para o CFD
python robo_us100.py --yahoo NQ=F --ajuste -55
```

`--diario` (também no backtest) aceita um CSV com `data,open,high,low,close`: serve quando as velas de 5 min cobrem poucas semanas e não chegam para a média de 50 dias.

`--ajuste` soma pontos a todos os preços para os pôr ao nível do CFD. Calibra-o com um print da app: diferença = preço do US100 na app − preço da fonte. Os dados do Yahoo podem chegar com atraso; confirma sempre o preço na app antes de colocar a ordem.

### Alertas no telemóvel (Telegram)
1. No Telegram, fala com o **@BotFather** → `/newbot` → guarda o token.
2. Manda uma mensagem ao teu bot e abre `https://api.telegram.org/bot<TOKEN>/getUpdates` para ver o teu `chat.id`.
3. Corre o robô com:
```bash
export TELEGRAM_TOKEN="o_teu_token"
export TELEGRAM_CHAT_ID="o_teu_chat_id"
python robo_us100.py --yahoo ^NDX
```

### Registo
Cada sinal (entrado ou fora das regras) e cada saída ficam em `registo_robo.csv`, pronto para passar para o Diário de Trading (Execução = Simulado / Fora das regras).

### Testes
```bash
python -m pytest -q
```

### Resultados com dados reais (Kaggle, mar. 2017 – set. 2025, spread 3,5 pts)

| Teste | Trades | Acerto | R médio | Capital 5.000 USD → | Drawdown máx. |
|---|---|---|---|---|---|
| Backtest (janelas 14:45–16:30 e 19:30–20:50) | 988 | 50% | −0,07R | 1.108 USD | −80% |
| Robô com as regras do plano (15:00–16:30, velas ≤ 40 pts) | 362 | 50% | −0,08R | 2.591 USD | −56% |
| Robô sem filtro de velas | 527 | 49% | −0,11R | 1.447 USD | −72% |
| Robô + power hour | 568 | 50% | −0,08R | 1.845 USD | −66% |
| Robô com as regras do plano, **sem spread** | 362 | — | +0,003R | — | — |

Leitura: antes de custos, os sinais ficam em zero (+0,003R por trade); o spread de 3,5 pts tira ~0,09R a cada trade e torna a estratégia perdedora. Só 2023 e 2025 deram resultado positivo, o que é pouco para confiar. **Com as regras atuais, a estratégia não tem vantagem estatística**: o robô serve para disciplina e execução, não é (ainda) uma fonte de lucro.

## Robô do ouro (`robo_ouro.py`)

Robô de sinais e backtest para o CFD de ouro (XAU/USD) em velas de 5 min, com a mesma gestão de risco do US100 (2% por trade, um trade de cada vez, paragem com 2 perdas seguidas ou −4%, tudo fechado antes das 20:55 de Lisboa).

| Setup | Range | Entrada (Lisboa) | Stop |
|---|---|---|---|
| **LONDRES** | Range asiático 00:00–08:00 | 1.º fecho de 5m fora do range, 08:00–11:00 | Lado oposto (ou meio) do range |
| **NY** | Primeiros 15 min de Nova Iorque | 1.º fecho fora do range, até às 17:00 | Lado oposto (ou meio) do range |

O ouro passou de ~1.200 para ~4.800 USD, por isso o stop mede-se pela volatilidade: só entra se o stop estiver entre 0,10 e 0,60 do ATR diário de 14 dias. O spread por defeito é 0,02% do preço (`--spread-pct`, ou `--spread` em USD). O ticket assume que 1 unidade = 1 USD por cada 1 USD de movimento: confirma na app.

```bash
# Dados: Kaggle "novandraanugrah/xauusd-gold-price-historical-data-2004-2024" (XAU_5m_data.csv, hora GMT+2/+3)
python robo_ouro.py --csv XAU_5m_data.csv --tz Europe/Athens --backtest --inicio 2015-01-01
python robo_ouro.py --csv XAU_5m_data.csv --tz Europe/Athens --validar        # escolhe em 2015–2021, testa em 2022+
python robo_ouro.py --csv XAU_5m_data.csv --tz Europe/Athens --replay --dia 2026-01-02 --alvo 3 --sem-parcial
python robo_ouro.py --yahoo GC=F --ajuste -20 --alvo 3 --sem-parcial          # ao vivo (calibra o --ajuste com a app)
```

### Resultados (Kaggle, jan. 2015 – jan. 2026)

Escolha feita só com 2015–2021 (24 combinações de alvo, saída parcial, stop e filtro de tendência); **todas as 24 perderam** dentro da amostra. A melhor (alvo 3R, sem parcial, stop no lado oposto, com filtro de tendência) foi testada uma vez em 2022–2026:

| Período | Trades | Acerto | Ganho / perda média | R médio | Capital 5.000 USD → | Drawdown |
|---|---|---|---|---|---|---|
| 2015–2021 (escolha) | 735 | 39,7% | +1,23R / −0,84R | −0,021R | 2.998 (−40%) | −61% |
| **2022–2026 (teste)** | 453 | 40,4% | +1,21R / −0,85R | **−0,017R** | **3.772 (−25%)** | −42% |
| 2022–2026 com spread de 0,01% | 453 | 41,1% | +1,26R / −0,86R | +0,010R | 4.808 (−4%) | −33% |
| 2022–2026 sem spread | 453 | — | — | +0,040R | — | — |

As compras do setup LONDRES pareciam boas em 2015–2021 (+0,05R) e 2022–2026 (+0,08R), mas falharam em 2008–2014, um período nunca usado (−0,03R): é ruído, não vantagem. **Conclusão: antes de custos há uma vantagem mínima (+0,04R por trade) que o spread do CFD anula. Não usar com dinheiro real.**
