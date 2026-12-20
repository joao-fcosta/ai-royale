# ai-royale — CR Overlay

Assistente visual em tempo real para Clash Royale rodando no **MSI App Player** (Windows).
Ele só **lê a tela** e desenha sugestões numa janela transparente por cima do jogo: não injeta código, não lê memória e não envia cliques nem teclas.

## Instalação

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Requer Python 3.12+ no Windows 10 (2004+) ou 11.

## 1. Calibração

Deixe o MSI App Player aberto **em retrato** (ex.: `540x960` ou `720x1280`) numa partida ou no treino, e rode:

```powershell
python -m src.main --calibrate
```

A janela de calibração mostra a captura ao vivo com a arena (grade 18x32), a barra de elixir, as 4 cartas e a próxima carta desenhadas por cima.

- Edite `config/rois.json` e **salve**: a janela recarrega na hora.
- Passe o mouse para ver a coordenada normalizada `x/y` e o tile da arena.
- **Arraste** um retângulo: o JSON `{"x":…, "y":…, "w":…, "h":…}` é impresso no terminal, pronto para colar.
- Teclas: `r` recaptura, `l` liga/desliga o modo ao vivo, `s` salva o print cru + o anotado em `captures/`, `q`/`Esc` sai.
- Também funciona com um print salvo: `python -m src.main --calibrate --image captures\raw_XXXX.png`.

Para confirmar a calibração, confira:

- **elixir**: a linha branca abaixo da barra deve acompanhar a parte rosa. Se não acompanhar, ajuste `elixir.hsv_lower/hsv_upper`.
- **cartas**: o valor `S` é a saturação média. Cartas que você consegue pagar ficam amarelas; as cinzas (sem elixir), vermelhas. Ajuste `cards.affordable_min_saturation` se necessário. Um slot vazio (logo depois de jogar uma carta) aparece como `vazio`.
- **batalha**: o topo da arena mostra `em batalha` / `FORA de batalha`. A detecção usa as cores da barra de elixir (`elixir.battle_min_coverage`). Fora de batalha o overlay se esconde.
- **área do jogo**: se a captura incluir a barra lateral ou o título do emulador, corte em pixels com `window.crop_px`.

## 2. Aprender as cartas do seu deck

```powershell
python -m src.main --learn-cards
```

Jogue uma partida de treino e vá ciclando o deck. Cada carta nova que aparecer colorida na mão é salva em `config/cards/carta_N.png`, e o modo termina sozinho depois de 8 cartas. Depois disso, **renomeie cada arquivo com o nome da carta** (ex.: `hog_rider.png`). Esse nome aparece no overlay e é usado pelo `card_roles` do `rules.json`.

O reconhecimento compara a arte da carta em tons de cinza, então funciona também com a carta acinzentada e com a próxima carta, que aparece menor. Se acertar pouco, ajuste `cards.min_match_score`.

## 3. Overlay

```powershell
python -m src.main                       # detector de tropas pelos selos de nível (padrão)
python -m src.main --debug               # já inicia com a grade, as ROIs e as caixas das tropas
python -m src.main --detector mock       # tropa falsa, para testar o pipeline sem jogar
python -m src.main --detector none       # só elixir e cartas
python -m src.main --detector yolo --weights modelos\cr.pt   # requer: pip install ultralytics
```

Teclas globais (funcionam com o jogo em foco): **F8** liga/desliga o debug · **F9** oculta/mostra · **F10** sai.

| Flag | Efeito |
|---|---|
| `--fps 20` | FPS alvo do loop de análise |
| `--window-title "texto"` | substring do título da janela (pode repetir); substitui `window.title_patterns` |
| `--always-visible` | mantém o overlay visível mesmo sem o emulador em foco |
| `--capturable` | deixa o overlay aparecer em prints e gravações (por padrão ele fica oculto da captura para não poluir a leitura) |
| `--rois` / `--rules` | caminhos alternativos para os arquivos de configuração |
| `--record` | grava frames das batalhas em `captures/session_*/` (base de dados para treinar o YOLO) |
| `--record-interval 1.0` | segundos entre frames gravados |

## 4. Detecção de tropas

O detector padrão (`--detector badge`) não precisa de treino. Toda tropa tem um **selo de nível** acima da cabeça, e a cor do selo diz o time: **carmim** para o inimigo e **azul** para o seu. O detector:

1. acha os dígitos do nível (brancos ou amarelos);
2. confere se a borda ao redor deles tem a cor de um selo;
3. considera que a tropa está logo abaixo do selo.

Esse método não identifica *qual* tropa é, mas dá posição e time, que é o que o motor de decisão usa. Rótulos de vida das torres são ignorados pelas áreas das torres (`troops.excluded_tiles`). Todos os limiares ficam na seção `troops` do `rois.json`.

### Rastreamento

As detecções de cada frame são ligadas em **trilhas** (`vision/tracker.py`). Cada trilha tem um id estável, posição suavizada e velocidade em tiles/s, medida numa janela de 0.25 s para não ser afetada pelo tremor da detecção. Uma trilha só aparece depois de 2 detecções e sobrevive até 0.6 s na posição prevista quando o detector falha, o que elimina a piscada. A defesa usa essa velocidade para mirar onde o inimigo vai estar em `defense.lead_seconds`. No debug, cada tropa mostra `#id`, tile e uma seta de velocidade. Os parâmetros ficam na seção `tracking` do `rois.json`.

### Rumo ao YOLO

Grave partidas e exporte um dataset com recortes da arena, já pré-rotulados pelo detector de selos:

```powershell
python -m src.main --record --record-interval 0.5
python -m src.tools.export_yolo captures\session_XXXX captures\session_YYYY --out datasets\cr_troops
```

Revise as caixas numa ferramenta de rotulagem (Label Studio, CVAT, Roboflow) e, se quiser, troque `ally_troop`/`enemy_troop` por classes de cada tropa. Depois treine e plugue os pesos:

```powershell
pip install ultralytics
yolo detect train data=datasets\cr_troops\data.yaml model=yolo11n.pt imgsz=640 epochs=100
python -m src.main --detector yolo --weights runs\detect\train\weights\best.pt
```

## Oponente: tropas, elixir e mão

O overlay mostra, no canto superior direito, o **elixir estimado do oponente**, a **mão prevista** e a **próxima carta** dele. Com o oponente sem elixir (`push.opponent_low_elixir`), o motor sugere punir com um ataque a partir de `push.punish_min_elixir`.

Como funciona (`vision/opponent.py`):

1. Cada tropa inimiga rastreada é identificada por votação na **biblioteca de tropas** (`config/troops/`, uma pasta por tropa).
2. Tropas que surgem juntas no lado do oponente formam **uma jogada**, decidida ~1 s depois. Ficam de fora:
   - **invocações**, como os morcegos em volta da Bruxa Sombria (`opponent.spawns`);
   - **reaparições** da mesma tropa depois que o rastreador a perdeu;
   - tropas vistas pela primeira vez no seu lado do rio.
3. **Elixir:** começa em 5, regenera 1 a cada 2.8 s (o dobro depois de 2 min) e desconta `opponent.card_costs` de cada jogada.
4. **Mão:** as 4 últimas cartas jogadas estão na fila do ciclo; o resto do deck conhecido está na mão.

Limitações:
- **Feitiços:** os do oponente não têm selo de nível e não são vistos, então o elixir estimado fica alto depois de um feitiço.
- **Início da partida:** com o overlay ligado no meio da partida, o elixir inicial e o início do elixir duplo ficam errados.

### Ensinar tropas novas

```powershell
python -m src.main --record --record-interval 0.2      # grave partidas (mais FPS = identificação mais rápida)
python -m src.tools.troop_library collect captures\session_XXXX
```

As tropas ainda desconhecidas são agrupadas em `config/troops/_novos/grupo_NN/`, cada grupo com um `_preview.jpg`. Para cada grupo:
- renomeie a pasta com o nome da tropa (o mesmo usado em `card_costs`, ex.: `hog_rider`) e mova-a para `config/troops/`;
- junte grupos da mesma tropa numa pasta só;
- apague grupos de lixo (explosões, texto).

`python -m src.tools.troop_library check` mede a precisão, classificando cada partida só com exemplos das outras.

## 5. Avaliar o motor com partidas gravadas

```powershell
python -m src.main --record --record-interval 0.5     # grave algumas partidas
python -m src.tools.evaluate captures\session_XXXX --csv jogadas.csv
```

A ferramenta reproduz cada partida pelo pipeline completo e compara o motor com o que você jogou:

- **Suas jogadas:** uma carta conhecida sai do slot, conferido pela queda de elixir com o custo em `card_costs`.
- **Onde você jogou:** a gota rosa com o custo ("-3") que o jogo mostra no ponto de deploy. Marcadores que ficam parados mais de 2.5 s são interface (ex.: botão da habilidade do herói) e são ignorados.
- **Métricas:**
  - sugestão antes da jogada e se era a mesma carta;
  - distância entre o tile sugerido e o real;
  - tempo de reação a ameaças (motor × você);
  - elixir desperdiçado;
  - sugestões ignoradas.
- **Arquivos:** o `--csv` salva todas as jogadas para análise. Sessões novas gravam `timestamps.csv`; nas antigas, `--interval` define o tempo entre frames.

## Como funciona

```
src/
├── capture/window_capture.py   localiza a janela (título → maior janela filha = área de render) e captura com mss
├── capture/recorder.py         grava frames de batalha para montar datasets
├── vision/layout.py            ROIs normalizadas (0..1) → pixels; grade da arena 18x32
├── vision/state_extractor.py   batalha/elixir (cor HSV), mão (vazio/pagável/nome), detect_troops(frame)
├── vision/card_classifier.py   reconhece cartas por correlação com os templates de config/cards/
├── vision/badge_detector.py    tropas e time pelos selos de nível
├── vision/tracker.py           trilhas entre frames: id, suavização, velocidade
├── tools/export_yolo.py        frames gravados → dataset YOLO pré-rotulado
├── tools/evaluate.py           replay de partidas: motor × suas jogadas
├── vision/deploy_markers.py    gota de custo de elixir no ponto de deploy
├── vision/troop_classifier.py  identifica tropas inimigas pela biblioteca config/troops/
├── vision/opponent.py          jogadas, elixir e mão prevista do oponente
├── vision/towers.py            torres de Princesa derrubadas
├── tools/troop_library.py      agrupa tropas novas para nomear e mede a precisão
├── vision/calibration.py       ferramenta interativa de calibração
├── decision/engine.py          regras: defender a ameaça mais próxima; com o elixir cheio, jogar na lane mais fraca
├── overlay/overlay_window.py   janela PySide6 transparente, sempre no topo e que deixa os cliques passarem
├── overlay/hotkeys.py          F8/F9/F10 sem precisar de foco
└── main.py                     CLI, thread de análise com FPS controlado → sinal Qt → overlay
config/
├── rois.json                   janela, ROIs e limiares de visão
├── cards/                      um PNG por carta conhecida (nome do arquivo = nome da carta)
└── rules.json                  heurísticas do motor de decisão
```

**Tiles da arena:** `tile_x` vai de 0 a 17 (da esquerda para a direita) e `tile_y` de 0 a 31 (de cima, lado inimigo, para baixo, o seu lado). O rio fica nas linhas 15 e 16.

**Regras (`config/rules.json`):**

- **Defesa:** um inimigo em `tile_y >= threat_row` dispara a sugestão. A posição fica `y_offset` tiles atrás dele, puxada até `pull_to_center` tiles para o centro.
- **Ataque:** com o elixir em `push.min_elixir` ou mais, sugere jogar em `positions.left` ou `positions.right`, na lane com menos inimigos.
- **Escolha da carta:** uma carta pagável segundo `card_preference`. Quando o nome da carta for conhecido, `card_roles` e `role_priority` passam a valer.
- **Posição de defesa por carta (`card_defense`):** `row` fixa uma linha (ex.: a Princesa sempre atrás das torres, na linha 27), `y_offset` define a distância atrás do inimigo (a Gangue de Goblins vai em cima dele) e `pull_to_center` define o quanto puxar a carta para o centro (a Torre Inferno puxa mais).
- **Posição de ataque por carta (`card_push_positions`):** cartas com alvo no lado inimigo, como o Barril de Goblin, só miram torres que ainda estão de pé; com as duas caídas, usam a posição `king`.
- **Counters (`counters`):** para cada tropa inimiga identificada, as suas cartas que respondem a ela, em ordem de preferência. Na defesa, o motor sugere o primeiro counter pagável. Feitiços só entram por aqui, mirados em cima da ameaça. A tabela padrão segue o que você costuma jogar contra cada tropa, respeitando a regra de usar só cartas que atingem o ar contra tropas aéreas.
- **Exclusões por modo (`mode_excluded_roles`):** uma win condition nunca é sugerida para defender.
- **Torres derrubadas:** cada torre de Princesa é monitorada pela cor do time. Ela é dada como destruída depois de ~2 s sem essa cor e não volta na mesma partida (seção `towers` do `rois.json`).
- **Estabilidade:** a sugestão se mantém por `hold_seconds`, e o `hysteresis_elixir` evita que ela pisque quando o elixir fica oscilando perto do limiar.

**Plugar o YOLO:** `YoloTroopDetector` roda o modelo no recorte da arena. Para definir o lado, o nome da classe precisa conter `enemy`, `red` ou `opponent` (inimigo), ou `ally`, `friendly` ou `blue` (aliado). Exemplo: `enemy_knight`. Para outro modelo, implemente o protocolo `TroopDetector.detect(frame, grid) -> list[Detection]`.

## Testes

```powershell
pip install -r requirements-dev.txt
python -m pytest
```

> Ferramentas de terceiros que dão vantagem em partidas podem violar os Termos de Serviço da Supercell. Use por sua conta e risco, de preferência no modo treino.
