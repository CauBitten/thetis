# Thetis — Few-Shot Action Recognition para Golpes de Tênis

Pesquisa e implementação de métodos de **Few-Shot Learning (FSL)** aplicados ao reconhecimento de ações específicas em vídeos de tênis. Os experimentos são conduzidos sobre o dataset [THETIS](https://github.com/THETIS-dataset/dataset), adaptado ao protocolo **N-way K-shot** padrão da literatura de Few-Shot Action Recognition (FSAR). Quatro métodos de FSAR são comparados com um modelo supervisionado convencional, em cinco modalidades.

---

## Contexto e motivação

O reconhecimento de ações em vídeo evoluiu fortemente com arquiteturas profundas treinadas em datasets massivos (Kinetics-400: 400 classes, pelo menos 400 clipes por classe). Em domínios esportivos específicos, no entanto, a anotação é cara e exige especialistas, e classes vizinhas (por exemplo, *saque plano* vs *saque slice*) têm baixa variância visual. No paradigma supervisionado tradicional, reconhecer um golpe novo exige coletar e anotar centenas de vídeos e treinar o modelo de novo.

Este projeto investiga como métodos de **Few-Shot Action Recognition** se comportam nesse cenário e se superam um modelo supervisionado convencional, com atenção a duas dificuldades específicas do tênis:

- diferença de nível técnico entre os jogadores (o THETIS tem iniciantes e especialistas);
- granularidade fina entre classes vizinhas, que compartilham boa parte da cinemática.

A avaliação segue o protocolo **N-way K-shot** consolidado por Snell et al. (Prototypical Networks): o modelo recebe N classes novas com K exemplos rotulados (suporte) e classifica consultas dessas classes.

---

## Perguntas de pesquisa

1. Métodos de FSAR reconhecem golpes de tênis ausentes do treinamento, a partir de 1 ou 5 vídeos rotulados por classe, melhor que um modelo supervisionado convencional?
2. Quanto dessa diferença vem do treinamento em episódios e quanto do classificador usado no teste?
3. Como o desempenho varia entre as cinco modalidades do THETIS?
4. O que acontece quando suporte e consulta vêm de jogadores de níveis técnicos diferentes?

---

## Métodos avaliados

A comparação cobre quatro métodos de FSAR e um modelo supervisionado de referência:

| Família | Método | Extrator (pré-treinamento) | Referência |
| --- | --- | --- | --- |
| Metric learning | Prototypical Networks (ProtoNet) | R(2+1)D-18 (Kinetics-400) | Snell et al. (2017) |
| Cross-attention temporal | TRX | ResNet-50 (ImageNet) | Perrett et al. (2021) |
| Alinhamento multi-velocidade (vídeo + texto) | MVP-Shot | CLIP ResNet-50 | Qu et al. (2025) |
| Multimodal (vídeo + texto) | SAFSAR | VideoMAE-Base (Kinetics-400) + BERT-Base | Tang et al. (2024) |
| Supervisionado convencional | *Baseline* de Chen et al. | R(2+1)D-18 (Kinetics-400) | Chen et al. (2019) |

O ProtoNet e o supervisionado usam o mesmo extrator, o mesmo pré-treinamento e os mesmos dados, o que isola o efeito do treinamento em episódios. O supervisionado é avaliado com dois classificadores no teste: uma camada linear ajustada no suporte e o protótipo mais próximo.

A intenção não é propor uma arquitetura nova, mas comparar sistematicamente as abordagens no domínio do tênis.

---

## Resultados

Acurácia média de meta-teste (%) em 1.000 episódios 3-way, nos três golpes ausentes do treinamento (`backhand2hands`, `forehand_volley`, `slice_service`). Cada célula traz 1-shot / 5-shot.

| Método | RGB | Profundidade | Silhueta | Esqueleto 2D | Esqueleto 3D |
| --- | --- | --- | --- | --- | --- |
| ProtoNet | 81,7 / 90,9 | 77,1 / 86,2 | 76,1 / 84,8 | 78,5 / 89,2 | 79,0 / 84,0 |
| TRX | 91,3 / 93,2 | 82,4 / 92,2 | 83,1 / 89,8 | 86,7 / 88,8 | 81,0 / 86,7 |
| MVP-Shot | 77,0 / 85,3 | 59,9 / 82,6 | 60,4 / 76,6 | 58,5 / 80,3 | 57,6 / 77,9 |
| SAFSAR | 73,9 / 85,9 | 81,5 / 81,0 | 77,5 / 75,4 | 79,1 / 79,1 | 65,7 / 76,9 |
| Supervisionado + protótipo | 75,3 / 85,2 | 74,4 / 85,5 | 71,1 / 82,4 | 74,2 / 86,4 | 69,6 / 80,4 |
| Supervisionado + linear | 75,9 / 84,6 | 74,4 / 83,0 | 70,9 / 81,4 | 75,2 / 83,7 | 69,1 / 78,5 |

- Com o mesmo extrator, o ProtoNet supera o supervisionado nas dez combinações de modalidade e K, por 0,7 a 9,5 pontos percentuais.
- O TRX tem a maior acurácia em nove das dez combinações.
- O MVP-Shot e o SAFSAR ficam abaixo do supervisionado em 14 das 20 combinações.
- Com suporte de especialistas e consulta de iniciantes, todas as configurações perdem acurácia em 5-shot, 3,2 pontos percentuais em média.

Cada configuração foi treinada uma única vez, com uma única partição de classes. As 180 avaliações (6 configurações × 5 modalidades × 2 valores de K × 3 cenários), com intervalo de confiança e F1 por classe, estão em [`experiments/results.csv`](experiments/results.csv).

---

## Dataset experimental: THETIS

Os experimentos usam o **THETIS (Three dimEnsional TennIs Shots)**, capturado com Kinect:

- **8.374 vídeos** de **1.980 execuções** (55 jogadores × 12 golpes × 3 repetições); os esqueletos existem para 1.217 delas
- **55 sujeitos**: p1–p31 iniciantes, p32–p55 especialistas
- **12 classes**: Backhand, Backhand 2 mãos, Backhand slice, Backhand volley, Forehand flat, Forehand open stance, Forehand slice, Forehand volley, Serviço flat, Serviço kick, Serviço slice, Smash
- **5 modalidades**: RGB, Depth, Mask (silhueta), Skeleton 2D, Skeleton 3D (os esqueletos são vídeos do esqueleto renderizado, não coordenadas)

> **Observação metodológica.** O THETIS, em sua forma original, possui centenas de exemplos por classe e portanto não é, por si só, um benchmark few-shot. Neste projeto ele é usado como base experimental: subamostragens controladas das 12 classes geram episódios **N-way K-shot** (5-way no meta-treino e 3-way em validação e teste, com K = 1 e K = 5) que simulam o cenário de escassez de dados. A divisão de classes entre meta-train, meta-val e meta-test está na seção [Splits](#splits).

---

## Estrutura do projeto

```text
Thetis/
├── dataset/                    # Clone do repositório THETIS (não versionado)
│   ├── VIDEO_RGB/
│   ├── VIDEO_Depth/
│   ├── VIDEO_Mask/
│   ├── VIDEO_Skelet2D/
│   └── VIDEO_Skelet3D/
│
├── data/                       # Dados processados (não versionados)
│   ├── processed/              # Manifesto, relatório de integridade e lista de
│   │                           # clipes excluídos
│   └── episodes/               # Episódios N-way K-shot pré-amostrados
│       ├── meta_train/
│       ├── meta_val/
│       └── meta_test/
│
├── src/
│   ├── data/
│   │   ├── loader.py           # Parsing das sequências e modalidades
│   │   ├── episode_sampler.py  # Amostragem N-way K-shot (suporte + consulta)
│   │   └── augment.py          # Aumentação espaço-temporal
│   ├── models/
│   │   ├── base.py             # Interface episódica comum (support_state / query_logits)
│   │   ├── encoders.py         # Encoders de vídeo (R(2+1)D-18, VideoMAE) e por frame (ResNet-50, CLIP)
│   │   ├── factory.py          # config → encoder + cabeça (registro METHODS)
│   │   ├── protonet.py         # Prototypical Networks
│   │   ├── trx.py              # TRX (cross-attention temporal)
│   │   ├── mvp_shot.py         # MVP-Shot (alinhamento multi-velocidade, vídeo + texto)
│   │   ├── safsar.py           # SAFSAR (vídeo + texto)
│   │   └── supervised.py       # Supervisionado de referência (Baseline de Chen et al.)
│   ├── training/
│   │   ├── meta_trainer.py     # Meta-treino episódico e treino supervisionado
│   │   ├── eval_episodic.py    # Avaliação N-way K-shot
│   │   ├── summarize_results.py  # Reúne as avaliações em experiments/results.csv
│   │   └── article_results.py  # Gera as tabelas e figuras do artigo
│   └── utils/
│       ├── metrics.py          # Acurácia média por episódio, IC 95%, F1
│       └── viz.py              # Visualização de episódios e confusões
│
├── notebooks/
│   ├── 01_eda.ipynb            # Análise exploratória do THETIS
│   ├── kaggle_train_protonet.ipynb    # Meta-treino no Kaggle (5 modalidades × 1/5-shot, com --resume)
│   ├── kaggle_train_trx.ipynb         # Idem para o TRX (ResNet-50 por frame)
│   ├── kaggle_train_mvp_shot.ipynb    # Idem para o MVP-Shot (CLIP ResNet-50 + texto)
│   ├── kaggle_train_safsar.ipynb      # Idem para o SAFSAR (VideoMAE-Base + BERT)
│   ├── kaggle_train_supervised.ipynb  # Treino supervisionado (um modelo por modalidade)
│   └── kaggle_eval_parecer.ipynb      # Só avaliação: cenários de mesmo nível e --cl2n (parecer)
│
├── experiments/
│   ├── configs/                # Um .yaml por experimento (método × modalidade × N × K)
│   │   └── README.md           # Referência das chaves de config (defaults, VRAM, limitações)
│   ├── logs/                   # Logs de treino (versionados)
│   └── results.csv             # Todas as avaliações de meta-teste (versionado)
│
├── outputs/
│   ├── checkpoints/            # Pesos salvos (não versionados)
│   └── results/                # Métricas e matrizes de confusão por avaliação (não versionadas)
│
├── tests/
│   ├── test_data.py
│   ├── test_episode_sampler.py
│   ├── test_models.py
│   ├── test_trx.py
│   ├── test_mvp_shot.py
│   ├── test_safsar.py
│   ├── test_supervised.py
│   └── test_training.py
│
├── docs/
│   ├── article/                # Fonte LaTeX do artigo (não versionada)
│   └── notes.md                # Anotações de pesquisa
│
├── README.md
├── pyproject.toml
├── uv.lock
├── Makefile
└── .gitignore
```

---

## Instalação

### 1. Clonar este repositório

```bash
git clone <url-deste-repo> Thetis
cd Thetis
```

### 2. Instalar dependências com uv

```bash
uv venv
uv sync
```

> Para executar comandos Python sem ativar manualmente o ambiente virtual, use `uv run <comando>`.

### 3. Clonar o dataset THETIS

```bash
git clone https://github.com/THETIS-dataset/dataset dataset
```

> O dataset contém vídeos pesados (dezenas de GB). A pasta `dataset/` está no `.gitignore` e **não deve ser versionada**.

### 4. Pré-processar dados

```bash
make preprocess
# ou diretamente:
uv run python src/data/loader.py --input dataset/ --output data/ --seed 42 --full-integrity
```

Isso gera, entre outros artefatos:

- `data/processed/manifest.csv`: tabela por amostra (sujeito, ação, modalidade, sequência, caminho).
- `data/processed/excluded_clips.json`: clipes descartados da amostragem por
  modalidade (em branco e duplicatas byte a byte). Consumido pelo sampler quando
  `data.exclude_defective: true`, que é o padrão em todos os configs.
- `data/processed/integrity_report.json`: relatório de integridade e cobertura por modalidade/classe.
  Inclui três checagens de defeito de dados: `key_collisions` (dois arquivos da
  mesma modalidade caindo na mesma chave `(actor, ação, sequência)`),
  `duplicate_files` (clipes byte a byte idênticos — o THETIS preenche repetições
  faltantes copiando outro take: 28 grupos, 56 arquivos) e
  `cross_modality_alignment` (linhas cujas modalidades discordam na contagem de
  frames) e `degenerate_clips` (vídeos totalmente em branco — a segmentação do
  Kinect falha e grava 27 máscaras 100% pretas). Essas exigem `--full-integrity`.
  O `make preprocess` imprime um resumo. Ver
  [`experiments/configs/README.md`](experiments/configs/README.md) para o que cada
  uma significa, o defeito já corrigido no `skeleton_2d` e o impacto medido em
  cada modalidade.
- `data/processed/counts_by_modality_action.csv`: contagens por modalidade e ação.

### 5. Construir os splits episódicos

O default da Fase 2 é a partição **6/3/3** das 12 classes com **n_way assimétrico** (5-way em meta_train; 3-way em meta_val/meta_test). Esse é o máximo viável dado o orçamento de 12 classes — ver a seção [Splits](#splits) abaixo.

```bash
make episodes-6-3-3
# ou diretamente:
uv run python src/data/episode_sampler.py \
    --manifest data/processed/manifest.csv \
    --output data/episodes/ \
    --n-way 5 --n-way-val 3 --n-way-test 3 \
    --k-shot 5 --q-query 15 \
    --train-classes 6 --val-classes 3 --test-classes 3 \
    --episodes-per-split 1000 \
    --seed 42
```

Parâmetros do alvo `make episodes` (sobrescreva via linha de comando):

- `N_WAY=5`, `N_WAY_VAL=3`, `N_WAY_TEST=3`, `K_SHOT=5`, `Q_QUERY=15`
- `EPISODES_PER_SPLIT=1000`
- `N_TRAIN=6`, `N_VAL=3`, `N_TEST=3`
- `MANIFEST=data/processed/manifest.csv`, `EPISODES_DIR=data/episodes/`, `SEED=42`

Exemplo de variação 1-shot:

```bash
make episodes-6-3-3 K_SHOT=1
```

Esse comando produz:

- `data/episodes/meta_train/`, `meta_val/`, `meta_test/`: episódios serializados (JSONL).
- `data/episodes/split_metadata.json`: classes em cada partição, n_way por split, seed e parâmetros (N, K, Q).

A divisão de classes entre meta-train/val/test é fixada por configuração para garantir que classes vistas em meta-treino não apareçam em meta-teste.

#### Splits

THETIS tem **12 classes**, o que não comporta 5-way em todos os splits ao mesmo tempo. A escolha desta fase:

| Split | Classes | n_way | Justificativa |
| --- | --- | --- | --- |
| meta_train | 6 | 5 | Maior n_way viável para reportar como headline. |
| meta_val | 3 | 3 | Todas as 3 classes em cada episódio (limite duro pelo orçamento). |
| meta_test | 3 | 3 | Idem. |

Isso registra **n_way_per_split** em `split_metadata.json` e diverge intencionalmente do "5-way puro" da literatura — alternativa seria reduzir tudo para 4-way (4/4/4). A comparação entre métodos continua justa porque todos rodam sob o mesmo protocolo. Tennis7 entra na Fase futura como dataset complementar para reportar 5-way uniforme.

---

## Uso

### Meta-treinar o baseline ProtoNet

```bash
# RGB, 5-way 5-shot (val/test rodam 3-way conforme o split 6/3/3)
make train TRAIN_CONFIG=experiments/configs/protonet_rgb_5w5s.yaml

# ou diretamente:
uv run python src/training/meta_trainer.py \
    --config experiments/configs/protonet_rgb_5w5s.yaml
```

Smoke-test do pipeline (1 epoch × 2 episódios, encoder com peso aleatório — bom para validar configs novas em segundos):

```bash
uv run python src/training/meta_trainer.py \
    --config experiments/configs/protonet_rgb_5w5s.yaml \
    --smoke
```

### Meta-treinar o TRX

```bash
uv run python src/training/meta_trainer.py \
    --config experiments/configs/trx_rgb_5w5s.yaml
```

Mesmos splits, episódios e avaliação do ProtoNet; muda o encoder (ResNet-50
ImageNet, por frame), `frame_count: 8` e a amostragem temporal do treino
(`segment`). Os detalhes e o que difere do artigo estão na seção "TRX" de
[`experiments/configs/README.md`](experiments/configs/README.md).

### Meta-treinar o MVP-Shot

```bash
uv run python src/training/meta_trainer.py \
    --config experiments/configs/mvp_shot_rgb_5w5s.yaml
```

Mesmo protocolo de dados do TRX (8 frames, `segment`, 112²), com backbone CLIP
ResNet-50 e o nome da classe como texto no suporte. O primeiro uso baixa os
pesos do CLIP via `open_clip_torch` (~390 MB). O artigo não publicou código: as
escolhas que ele deixa em aberto estão na seção "MVP-Shot" de
[`experiments/configs/README.md`](experiments/configs/README.md).

### Meta-treinar o SAFSAR

```bash
uv run python src/training/meta_trainer.py \
    --config experiments/configs/safsar_rgb_5w5s.yaml
```

Mesmo protocolo de dados do TRX e do MVP-Shot (8 frames, `segment`, 112²), com
VideoMAE-Base (3D) e as descrições dos golpes codificadas pelo BERT. O primeiro
uso baixa os pesos do Hugging Face via `transformers` (~800 MB). O artigo não
publicou código: as escolhas que ele deixa em aberto estão na seção "SAFSAR" de
[`experiments/configs/README.md`](experiments/configs/README.md).

### Treinar o modelo supervisionado

```bash
uv run python src/training/meta_trainer.py \
    --config experiments/configs/supervised_rgb.yaml
```

*Baseline* de Chen et al.: mesmo encoder, dados e split do ProtoNet, com treino
convencional (entropia cruzada nas 6 classes de meta-treino, sem episódios). O
treino não depende de K, então há um config por modalidade e um único modelo,
avaliado em 1-shot e em 5-shot. Detalhes na seção "Supervisionado" de
[`experiments/configs/README.md`](experiments/configs/README.md).

Cada run grava, **a cada época**:

- `outputs/checkpoints/<run_id>/last.pt` (modelo + optimizer + histórico) e `best.pt` (melhor val_acc)
- `experiments/logs/<run_id>/training.json` (curvas de loss/acc, segundos por época, config + splits)

### Retomar um treino interrompido

`--resume` continua da época seguinte à do `last.pt` — o alvo é `optim.epochs`
da config, então dá para treinar em blocos (20 → 40 → 50 épocas) aumentando
esse número entre as sessões:

```bash
# retoma de outputs/checkpoints/<run_id>/last.pt (começa do zero se não houver)
uv run python src/training/meta_trainer.py \
    --config experiments/configs/protonet_rgb_5w1s.yaml --resume

# ou de um checkpoint específico
uv run python src/training/meta_trainer.py \
    --config experiments/configs/protonet_rgb_5w1s.yaml \
    --resume outputs/checkpoints/<run_id>/last.pt
```

Os episódios são endereçados por índice e o sampler é determinístico por índice,
então a run retomada vê a mesma sequência de episódios de uma run contínua (só o
RNG de augmentation reinicia).

### Treinar no Kaggle

Quem não tem GPU local roda por `notebooks/kaggle_train_protonet.ipynb` (ou
`kaggle_train_trx.ipynb` / `kaggle_train_mvp_shot.ipynb` /
`kaggle_train_safsar.ipynb` / `kaggle_train_supervised.ipynb`), que clona este
repositório, monta a config derivada e treina. Ele serve as cinco
modalidades × {1-shot, 5-shot}: escolha `MODALITY` e `K_SHOT` na seção 1 e o
resto do notebook se ajusta.

Os dados entram como *Dataset* anexado, o manifesto é regenerado a partir da
árvore da modalidade, e o treino usa `--resume`, porque uma sessão do Kaggle
(~12 h) não cobre as 50 épocas.

### Avaliação episódica

```bash
make eval CHECKPOINT=outputs/checkpoints/<run_id>/best.pt

# ou diretamente, escolhendo o JSONL de episódios:
uv run python src/training/eval_episodic.py \
    --checkpoint outputs/checkpoints/<run_id>/best.pt \
    --episodes data/episodes/meta_test/episodes.jsonl
```

A métrica principal é **acurácia média sobre N episódios de teste**, reportada com **intervalo de confiança de 95%** (Student-t), conforme convenção da literatura de FSAR. Os resultados ficam em `outputs/results/<run_id>/`:

- `metrics.json`: mean ± IC 95%, acurácias por episódio, lista de classes.
- `confusion.csv` + `confusion.png`: matriz de confusão por classe canônica.

**Supervisionado**: o mesmo modelo é avaliado com `--k-shot 1` e `--k-shot 5`
(arquivos `metrics_<k>shot.json`). `--head protonet` troca o classificador linear
pela regra do protótipo mais próximo, mantendo o encoder do checkpoint (arquivos
`metrics_<k>shot_protonet*.json`):

```bash
uv run python src/training/eval_episodic.py \
    --checkpoint outputs/checkpoints/supervised_rgb/best.pt --k-shot 5 --head protonet
```

`--cl2n` centraliza os vetores na média do meta-treino e os normaliza (L2) antes dos
protótipos, como no SimpleShot. Só vale com a regra do protótipo (`--head protonet` ou
um checkpoint do ProtoNet) e acrescenta `_cl2n` ao nome dos arquivos.

**Cenários de nível técnico** (pergunta de pesquisa 4): `--speed-split beginner_to_expert`
monta os episódios de meta-teste com suporte só de iniciantes (p1–p31) e consulta
só de especialistas (p32–p55); `expert_to_beginner` faz o contrário.
`beginner_to_beginner` e `expert_to_expert` mantêm o nível e, como nos outros dois,
nenhum jogador aparece no suporte e na consulta do mesmo episódio. Usa o mesmo
checkpoint, sem treinar de novo, e grava `metrics_<modo>.json` /
`confusion_<modo>.png` ao lado dos arquivos padrão. A opção mantém o nome
`--speed-split`, mas os cenários separam os jogadores por nível; a velocidade de
execução não é medida.

```bash
uv run python src/training/eval_episodic.py \
    --checkpoint outputs/checkpoints/<run_id>/best.pt --speed-split beginner_to_expert
```

### Consolidar os resultados e gerar as tabelas do artigo

```bash
uv run python src/training/summarize_results.py   # outputs/results/*/metrics*.json → experiments/results.csv
uv run python src/training/article_results.py     # results.csv → docs/article/tables e docs/article/figures
```

`outputs/` não é versionado, então `experiments/results.csv` é o registro
versionado dos números reportados. Rode os dois scripts sempre que uma run for
retreinada ou reavaliada.

### Rodar os testes

```bash
uv run pytest tests/
```

### Comandos via Makefile

```bash
make preprocess        # constrói manifest, integrity report e label index
make episodes-6-3-3    # constrói os splits 6/3/3 com n_way assimétrico (5/3/3)
make train             # meta-treina (default: ProtoNet RGB 5w1s)
make eval              # avalia um checkpoint em meta_test
make test              # roda a suíte de testes
make clean             # apaga data/processed, checkpoints, resultados e experiments/logs
```

---

## Convenções de nomenclatura do THETIS

Cada arquivo de vídeo segue o padrão `{actor}_{action}_{sequence}.avi`.

| Código no arquivo | Ação |
| --- | --- |
| `backhand` | Backhand |
| `backhand2h` | Backhand com duas mãos |
| `bslice` | Backhand slice |
| `foreflat` | Forehand flat |
| `foreopen` | Forehand open stance |
| `fslice` | Forehand slice |
| `serflat` | Serviço flat |
| `serkick` | Serviço kick |
| `serslice` | Serviço slice |
| `smash` | Smash |
| `fvolley` | Forehand volley |
| `bvolley` | Backhand volley |

---

## Configuração de experimentos

Cada experimento é definido por um arquivo `.yaml` em `experiments/configs/`.
Todos seguem o **mesmo schema**, com todas as chaves lidas pelo código escritas
explicitamente — entre dois configs do mesmo método só mudam `run_id`,
`modalities` e `episode.k_shot`. A referência completa de cada chave (defaults, efeito em
VRAM/velocidade, limitações conhecidas) está em
[`experiments/configs/README.md`](experiments/configs/README.md).

```yaml
# experiments/configs/protonet_skeleton3d_5w5s.yaml
method: protonet              # protonet | trx | mvp_shot | safsar | supervised
run_id: protonet_skeleton3d_5w5s   # fixa outputs/checkpoints/<run_id> e logs/<run_id>

modalities:                   # a Fase 2 aceita uma modalidade por config
  - skeleton_3d

encoder:
  name: r2plus1d_18
  pretrained: true
  batch_size: 16              # vídeos por chunk do encoder; hiperparâmetro (BatchNorm), não knob de OOM
  gradient_checkpointing: true  # parte do protocolo: altera as estatísticas do BatchNorm

episode:
  n_way: 5
  n_way_val: 3                # split 6/3/3: val/test rodam 3-way
  n_way_test: 3
  k_shot: 5
  q_query: 15
  episodes_per_epoch: 200
  episodes_meta_val: 100
  episodes_meta_test: 1000

optim:
  epochs: 50
  learning_rate: 0.0001
  weight_decay: 0.0
  eval_every: 5
  fp16: true                  # autocast AMP (CUDA)
  stream_query: true          # query em micro-batches; parte do protocolo (lotes do BatchNorm)

data:
  manifest_path: data/processed/manifest.csv
  dataset_root: dataset
  train_classes: 6
  val_classes: 3
  test_classes: 3
  frame_count: 16
  resize_size: 128
  spatial_size: 112
  cache_decoded: true         # decode 1x -> RAM (~1,9 GB); remove o gargalo de I/O
  exclude_defective: true     # pula clipes em branco e duplicatas byte a byte do THETIS

seed: 42
```

O baseline ProtoNet cobre as 5 modalidades × {1-shot, 5-shot} — 10 configs, um
por combinação:

| Modalidade | 5-way 1-shot | 5-way 5-shot |
| --- | --- | --- |
| `rgb` | `protonet_rgb_5w1s.yaml` | `protonet_rgb_5w5s.yaml` |
| `depth` | `protonet_depth_5w1s.yaml` | `protonet_depth_5w5s.yaml` |
| `mask` | `protonet_mask_5w1s.yaml` | `protonet_mask_5w5s.yaml` |
| `skeleton_2d` | `protonet_skeleton2d_5w1s.yaml` | `protonet_skeleton2d_5w5s.yaml` |
| `skeleton_3d` | `protonet_skeleton3d_5w1s.yaml` | `protonet_skeleton3d_5w5s.yaml` |

O TRX, o MVP-Shot e o SAFSAR têm os mesmos 10, com prefixos `trx_`,
`mvp_shot_` e `safsar_` (`trx_rgb_5w1s.yaml`, …, `safsar_skeleton3d_5w5s.yaml`).
O supervisionado tem um config por modalidade, sem K (`supervised_rgb.yaml`, …,
`supervised_skeleton3d.yaml`).

Cenários avaliados:

- meta-treino **5-way** e teste **3-way**, com **1-shot** e **5-shot**;
- cinco modalidades, uma por config: RGB, profundidade, silhueta e esqueletos 2D e 3D;
- cenários de nível técnico: episódios em que o suporte vem de iniciantes (p1–p31) e a consulta de especialistas (p32–p55), e vice-versa.

---

## Contribuição

- Comparação entre quatro métodos de FSAR e um modelo supervisionado convencional no reconhecimento de golpes de tênis, em cinco modalidades.
- Comparação controlada (mesmo extrator, pré-treinamento e dados) que separa o efeito do treinamento em episódios do efeito do classificador usado no teste.
- Protocolo de avaliação episódica reproduzível sobre o THETIS: os mesmos 1.000 episódios de teste para todos os métodos, com configs, logs de treino e resultados versionados.
- Análise por classe e dos cenários em que suporte e consulta vêm de jogadores de níveis técnicos diferentes.

---

## Citação

Se este trabalho usar o dataset THETIS, cite:

```bibtex
@inproceedings{gourgari2013thetis,
  title     = {THETIS: Three dimensional tennis shots a human action dataset},
  author    = {Gourgari, S. and Goudelis, G. and Karpouzis, K. and Kollias, S.},
  booktitle = {Proceedings of the IEEE conference on computer vision and pattern recognition workshops},
  pages     = {676--681},
  year      = {2013}
}
```
