# Notas de pesquisa — Thetis

Decisões registradas em ordem cronológica reversa. Cada entrada explica
o que foi escolhido, alternativas consideradas e os riscos conhecidos.

---

## 2026-12-19 — Resultados de mesmo nível e CL2N no artigo

**`tables/cenarios.tex`**: acurácia média das cinco modalidades nos cinco cenários
(padrão, I→I, E→I, I→E, E→E). **`tables/controlada.tex`** ganha dois blocos: o efeito
da CL2N no supervisionado com protótipo e ProtoNet − supervisionado com CL2N.

- **Por quê**: a média por cenário mostra o quadro 2×2 (nível do suporte × nível da
  consulta) numa tabela só; a `nivel.tex` por modalidade continua, porque o texto
  conta casos nela. A CL2N fica fora da `resultados.tex` para não mexer no negrito,
  na figura de curvas e nas contagens já conferidas pelo orientador.
- **Achados**: o nível da consulta domina (E→E > E→I nos 60 casos); com consultas de
  iniciantes, suporte de especialistas não é pior. O ProtoNet fica acima do
  supervisionado com CL2N nas 10 combinações (+0,9 a +8,1 p.p.).
- **Risco**: diferenças entre cenários não são pareadas (episódios diferentes), com
  IC de até ±1,3 p.p. O ProtoNet perde para o supervisionado com protótipo em
  profundidade, K = 5, com consultas de iniciantes (−4,6 e −3,9 p.p.); está no texto.

---

## 2026-12-18 — Empates pela diferença pareada e curvas do supervisionado

**Negrito da tabela de resultados**: passa a marcar o melhor de cada coluna e as
configurações cuja diferença por episódio para ele tem IC de 95% que inclui o zero.

- **Por quê**: o texto já usava a diferença pareada na comparação controlada, e o
  parecer apontou que os empates citados na Discussão não tinham IC pareado. Com
  o critério novo, dois "empates" somem: TRX − SAFSAR em profundidade com K = 1
  (+0,88 ± 0,71 p.p.) e ProtoNet − TRX em esqueleto 2D com K = 5 (+0,38 ± 0,36).
- **Alternativa considerada**: manter a sobreposição de IC. É mais conservadora,
  mas ignora que os episódios são os mesmos e dava dois critérios no mesmo texto.

**`figures/supervisionado.pdf`**: acurácia de treino e de validação do supervisionado
por época, para responder ao orçamento de treino desigual (o ProtoNet faz 3 a 5
vezes mais passos e vê 16 a 33 vezes mais vídeos).

- **Risco**: no esqueleto 3D a acurácia de treino termina em 86%, e as curvas não
  descartam que mais treino ajudaria ali. Um supervisionado com 10.000 passos fica
  para quando houver GPU.

---

## 2026-12-17 — Cenários de mesmo nível, CL2N e avaliação sobre vetores guardados

Pedidos do parecer do orientador que só exigem nova avaliação.

**Cenários `beginner_to_beginner` e `expert_to_expert`**: completam a grade 2×2 de
nível do suporte × nível da consulta. Em cada episódio, os jogadores do nível são
divididos ao acaso em duas metades, uma para o suporte e outra para a consulta.

- **Por quê**: em `beginner_to_expert` e `expert_to_beginner`, suporte e consulta
  nunca têm jogador em comum. Sem a mesma restrição, os cenários novos mudariam o
  nível e a repetição de jogadores ao mesmo tempo.
- **Alternativa considerada**: tirar da consulta só os jogadores sorteados para o
  suporte. Com K = 5 são até 15 dos 24 especialistas, e faltariam consultas nos
  esqueletos.
- **Risco**: nos esqueletos, algumas metades não têm 15 consultas por classe; a
  divisão é sorteada de novo até ter. O cenário padrão (`none`) continua permitindo
  o mesmo jogador nos dois lados.

**`--cl2n`**: centraliza os vetores na média dos clipes de meta-treino e normaliza em
L2 antes dos protótipos (SimpleShot). Vale também para o ProtoNet, para que a
comparação controlada possa usar a mesma regra de classificação nos dois.

**Vetores guardados**: a avaliação codifica cada clipe uma vez e monta os episódios
com os vetores, porque o encoder fica congelado e a transformação de teste não tem
sorteio. Os episódios dos cenários antigos não mudam.

---

## 2026-12-10 — Escopo final dos experimentos (versão do artigo)

Avaliados: ProtoNet, TRX, MVP-Shot e SAFSAR, mais o supervisionado de
referência com dois classificadores no teste (linear e protótipo). São
6 configurações × 5 modalidades × 2 valores de K × 3 cenários = 180 avaliações,
todas em `experiments/results.csv`.

**Fora do escopo** (apareciam no README como previstos e não foram implementados):

- VPD, SOAP e BAM + CML;
- pose 2D, fluxo óptico e embeddings de texto como modalidades complementares
  (`src/features/` nunca existiu); o texto entra só dentro do MVP-Shot e do SAFSAR;
- Tennis7 como dataset complementar (segue no README como extensão futura).

**Nomenclatura**: o artigo chama de "cenários de nível técnico" o que o código
chama de `--speed-split`. Os cenários separam os jogadores por nível (p1–p31
iniciantes, p32–p55 especialistas); a velocidade de execução não é medida.

**Riscos**:

- Cada configuração foi treinada uma única vez (seed 42), com uma única partição
  de classes; os intervalos de confiança só cobrem a variação entre episódios de
  teste.
- O MVP-Shot e o SAFSAR foram implementados a partir dos artigos, sem o código
  dos autores.

---

## 2026-11-16 — Modelo supervisionado de referência (Baseline de Chen et al.)

`method: supervised` (`src/models/supervised.py`): mesmo encoder (R(2+1)D-18,
Kinetics-400), mesmos dados e mesmo split do ProtoNet, com treino convencional
(entropia cruzada nas 6 classes de meta-treino, sem episódios). No teste o
encoder fica congelado e cada episódio ajusta um classificador linear novo nos
K exemplos de suporte; `eval_episodic.py --head protonet` troca esse
classificador pelo protótipo mais próximo.

Com isso há três configurações que diferem em um fator por vez:

- ProtoNet × supervisionado + protótipo: muda só o treino;
- supervisionado + protótipo × supervisionado + linear: muda só o classificador
  do teste.

O treino não depende de K: um modelo por modalidade, avaliado com `--k-shot 1`
e `--k-shot 5` nos mesmos episódios de teste dos métodos few-shot.

Esta é a comparação não episódica que a entrada "Splits cross-subject e
cross-action descartados" deixava em aberto. Ela não precisou dos splits
antigos, porque a avaliação continua episódica, em classes novas.

**Riscos**:

- O ajuste no suporte usa 100 épocas com lote 4, igual ao código dos autores
  (`methods/baselinefinetune.py`, `for epoch in range(100)`; conferido em
  2026-12-16). O artigo deles fala em "100 iterations", então o nosso texto cita
  a implementação.
- Os vetores comparados aos protótipos não são centralizados nem normalizados
  (como no SimpleShot), o que pode subestimar a referência.

---

## 2026-05-22 — Partição 6/3/3 com n_way assimétrico (substitui a 7/2/3)

Os experimentos usam 6 classes de meta-treino, 3 de meta-validação e 3 de
meta-teste, com episódios 5-way no treino e 3-way em validação e teste. Com
`seed=42`:

- `meta_train` (6): `backhand, backhand_volley, forehand_openstands, forehand_slice, kick_service, smash`
- `meta_val` (3): `backhand_slice, flat_service, forehand_flat`
- `meta_test` (3): `backhand2hands, forehand_volley, slice_service`

**Por quê**: 12 classes não comportam 5-way em todos os splits. Com 7/2/3 e
5-way, meta_val e meta_test eram pulados por terem menos de 5 classes (entrada
de 2026-05-05 abaixo). Com n_way por split, validação e teste rodam 3-way com
todas as classes do split em cada episódio.

**Alternativa considerada**: 4/4/4 com 4-way em todos os splits (README, seção
"Splits").

**Riscos**:

- Acurácias 3-way não são comparáveis às da literatura de FSAR, que reporta 5-way.
- O meta-teste tem só 3 classes, e uma delas (`slice_service`) é a de maior F1
  em todas as configurações.
- O default da CLI do `episode_sampler.py` continua 7/2/3; são os configs e o
  alvo `make episodes-6-3-3` que fixam 6/3/3.

---

## 2026-05-05 — Esqueletos tratados como vídeo (não como coordenadas T×J×C)

Inspecionando `dataset/VIDEO_Skelet2D/` e `dataset/VIDEO_Skelet3D/`, todos os
arquivos são `.avi` 640×480 com o esqueleto **renderizado** sobre fundo preto
— não há coordenadas brutas (`.txt`/`.csv`/`.mat`/`.npy`) em lugar algum do
clone do dataset. O README do THETIS confirma: a calibração de pose falhou
em ~38% das sequências (1217/1980), e o que existe é o vídeo de visualização.

**Decisão**: o `ThetisDataset` carrega esqueleto como vídeo, retornando os
frames em chaves explícitas `skeleton_2d_video` e `skeleton_3d_video`
(shape `(T, H, W, 3)` uint8). Coordenadas T×J×C ficam para um futuro
`src/features/pose.py` que extrai pose a partir do RGB (MediaPipe / OpenPose)
e materializa em `data/processed/pose/`. As chaves `skeleton_2d_coords` e
`skeleton_3d_coords` foram **reservadas** no `augment.py` (transforms de
coords são no-op enquanto as chaves não existem no dict).

**Alternativas consideradas**:

- Extrair pose on-the-fly no `__getitem__`: rejeitada — adiciona MediaPipe
  como dep core, é lenta o suficiente para gargalar o data loader.
- Pular esqueletos completamente: rejeitada — perde sinal disponível.

**Riscos**:

- O nome `skeleton_2d`/`skeleton_3d` em `MODALITIES` é intencionalmente o
  mesmo do dir físico, mas a chave de saída é `*_video`. Se um dia houver
  coordenadas, o esquema continua não-ambíguo, mas é preciso lembrar que
  `path_skeleton_2d` no manifest aponta para o **vídeo de visualização**.

---

## 2026-05-05 — Divisão de classes 7/2/3 com seed=42

> **Substituída** pela partição 6/3/3 (entrada de 2026-05-22 acima). Fica como
> registro; o default da CLI do sampler ainda é 7/2/3.

Mantive o default sugerido pelo orientador (7/2/3) e tornei configurável via
`--train-classes/--val-classes/--test-classes`. Com `seed=42` a divisão
determinística cai em:

- `meta_train` (7): `backhand, backhand_volley, forehand_flat, forehand_openstands, forehand_slice, kick_service, smash`
- `meta_val` (2): `backhand_slice, flat_service`
- `meta_test` (3): `backhand2hands, forehand_volley, slice_service`

**Observação**: a divisão **não** agrupa os três saques em meta-test (o que
seria interessante para testar generalização a uma família de movimentos
diferente). A seed atual espalha saques: `kick_service` em train,
`flat_service` em val, `slice_service` em test. Pode valer a pena fixar uma
seed específica que isole famílias (todos os saques em test, p.ex.) — fica
como decisão futura quando começarem os experimentos comparativos.

**Riscos**:

- Com 12 classes total, 5-way + 7/2/3 só cabe em meta_train (val tem 2,
  test tem 3 — abaixo de 5). O CLI hoje **pula** os splits subdimensionados
  com warning e marca `eligible: false` em `split_metadata.json`. Para
  obter episódios em val/test com 5-way, é preciso ajustar manualmente
  (`--train-classes 5 --val-classes 5 --test-classes 2`, p.ex.) ou usar
  `--n-way` menor.
- Validação reportada com classes diferentes a cada nova seed pode tornar
  comparação entre runs frágil — manter seed fixa em todos os experimentos
  e registrar split_metadata.json no log do experimento.

---

## 2026-05-05 — Episódios serializados como JSONL

`data/episodes/{split}/episodes.jsonl`, uma linha por episódio (objeto JSON).
Schema: `episode_id, split, n_way, k_shot, q_query, classes, support, query,
speed_split_mode, seed_used`. Os `support` e `query` são dicts
`{class_label: [sample_id, ...]}` — só IDs, sem duplicar features.

**Por quê JSONL e não Parquet**:

- Inspecionável com `head` / `grep` / `jq` — útil para debugar splits e
  verificar speed-robustness manualmente.
- Sem dependência adicional (`pyarrow` não entra no projeto).
- Tamanho desprezível: 1000 episódios 5-way 5-shot 15-query ≈ 200 KB.
  Parquet daria ~80 KB; a economia não justifica a perda de inspeção.
- Schema com lista variável de IDs por classe é mais natural em JSON do
  que em colunas Parquet.

**Risco**: se em algum momento os episódios forem materializados com
features (não só IDs), JSONL vira ineficiente — mudar para Parquet ou shards
binários. Hoje, os IDs apontam para o manifest e o `ThetisDataset` recarrega
features sob demanda.

---

## 2026-05-05 — Manifest wide-format (1 linha por sample, paths por modalidade)

Mudança em relação à versão anterior do `loader.py` (commit `461719e`),
que produzia long-format (~8374 linhas, uma por `(sample, modality)`).
Wide-format dá ~1980 linhas, com colunas `path_rgb`, `path_depth`,
`path_mask`, `path_skeleton_2d`, `path_skeleton_3d`. Modalidades faltantes
são string vazia `""`, não `NaN`.

**Por quê**:

- Casa diretamente com a API `ThetisDataset(modalities=[...])`: filtrar
  amostras com modalidades ausentes vira `df[df[col] != ""]` (uma linha
  por amostra simplifica `__len__`).
- O `sample_id` em wide-format é único e legível: `p10_forehand_volley_s1`,
  vs. `p10_forehand_volley_1_rgb_<hash>` em long-format.
- Long-format dava a ilusão de 8374 amostras quando, de fato, são 1980
  amostras observadas em até 5 modalidades.

**Operacional**:

- Todo leitor de manifest usa `pd.read_csv(..., keep_default_na=False)`
  para que `""` permaneça `""` no roundtrip CSV (sem virar `NaN`).
  Tests, `ThetisDataset`, `EpisodeSampler` — todos seguem essa convenção.
- Se precisar long-format para EDA, fazer `df.melt()` no notebook;
  não vale ter dois arquivos como source-of-truth.

---

## 2026-05-05 — `decord` opcional, `opencv-python` no core

Em `pyproject.toml`, `opencv-python>=4.8` é dependência obrigatória e
`decord>=0.6` está em `[project.optional-dependencies] fast`.
`_read_video()` tenta decord primeiro e cai em cv2 (`ImportError`).

**Por quê**:

- Em WSL2 + Python 3.13 (a config local), `decord` não tem wheels e
  build-from-source falha. opencv-python tem wheels manylinux estáveis.
- A diferença de performance importa em treino sério (decord é 3-5×
  mais rápido), mas para a smoke-test e os notebooks de EDA, cv2
  basta. Quem quiser performance extra: `uv add --optional fast decord`.

**Risco**: cv2 lê os frames como BGR; já normalizo para RGB no
`_read_video_cv2`. Se algum lugar do código esquecer disso (futuro
`src/features/pose.py`?), as cores ficam invertidas — vale documentar
no docstring do dataset (já está).

---

## 2026-05-05 — Splits cross-subject e cross-action descartados

A versão antiga do `loader.py` (commit `461719e`) escrevia
`data/splits/cross_subject.csv` e `data/splits/cross_action.csv` para
baselines não-episódicos. Decidimos **descartar** essas funções na nova
implementação.

**Por quê**: o protocolo FSAR é **inerentemente episódico**. Cross-action
splits são reproduzidos pelo `episode_sampler.py` (que particiona classes
em meta-train/val/test). Cross-subject não tem análogo direto em FSAR
mas, se um dia precisar, dá para gerar um manifest extra com a partição
de atores — não há motivo para isso ser responsabilidade do `loader.py`.

**Risco**: se quisermos comparar com algum baseline clássico não-episódico
(supervised closed-set), o split antigo precisa ser regenerado. Está em
`git show 461719e:src/data/loader.py` — função `build_cross_subject_split`
e `build_cross_action_split`.

---

## 2026-05-05 — Pandas pin relaxado para `>=2.2`

`pyproject.toml` original tinha `pandas>=3.0.2`. Pandas 3.x trouxe breaking
changes em copy-on-write default e dtypes nullable. `>=2.2` é mais seguro
e ainda moderno (Arrow-backed dtypes disponíveis quando precisar).

**Risco**: se um dia importarmos código que depende de comportamento
3.x-only (ex: `from pandas.api.types import some_3x_only_thing`), precisa
upgrade. Hoje, `loader.py` e `episode_sampler.py` usam só APIs estáveis
desde 2.0.

---

## 2026-05-05 — Pré-flight de splits subdimensionados (sampler CLI)

Quando o usuário pede `--n-way 5` mas o split tem menos classes (default
val=2, test=3), o `main()` do sampler **pula** o split com warning em vez
de falhar com exception. Splits pulados ficam marcados com
`"eligible": false` no `split_metadata.json`, e os JSONLs simplesmente
não são escritos para aquele split.

**Por quê**: falha hard interrompe o pipeline depois de já ter escrito
parte dos arquivos (estado parcial é pior que nenhum). E a maior parte
do valor já está em meta_train (1000 episódios) — não faz sentido abortar
porque val/test não cabem.

**Risco**: silêncio escondendo erro. Mitigado pela mensagem de warning
explícita ("Use --train/--val/--test-classes or lower --n-way") e pelo
campo `eligible` em metadata. Para CI/script automatizado, adicione
`--strict` (já existe a flag) — mas hoje ela só governa amostragem
intra-classe, não viabilidade de split. Posso estender se virar problema.
