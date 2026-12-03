# FalAI: análise de vídeos de aula com IA

O FalAI recebe o vídeo de uma aula e devolve uma página com o vídeo, legenda em português sincronizada, painel de slides clicável e busca na fala e nos slides. Também mede a qualidade e o tempo dos modelos (Whisper para a fala, Tesseract para os slides) com e sem ruído.

Projeto acadêmico da disciplina Redes Multimídia (EN05228, UFPA, Tema 9).

**Pergunta de investigação:** qual é o trade-off entre qualidade (WER/CER) e tempo de processamento de modelos de STT e OCR em vídeos de aula com ruído?

---

## Sumário

1. [Começo rápido](#1-começo-rápido): instalar e ver a página funcionando
2. [O que você quer fazer?](#2-o-que-você-quer-fazer)
3. [Instalação completa](#3-instalação-completa): sistemas, Docker, GPU
4. [Processar vídeos](#4-processar-vídeos): linha de comando e GUI
5. [Rodar os experimentos](#5-rodar-os-experimentos): dados, RQ1, F9, F10
6. [Onde ficam os arquivos](#6-onde-ficam-os-arquivos)
7. [Problemas comuns](#7-problemas-comuns)
8. [Referência](#8-referência): dispositivo, licenças, gabarito, estrutura do código

---

## 1. Começo rápido

Você precisa de **[`uv`](https://docs.astral.sh/uv/)** (ele baixa o Python 3.12 sozinho) e de **FFmpeg**. GPU é opcional.

```bash
# 1. FFmpeg (escolha a linha do seu sistema; veja a seção 3 para os outros)
sudo apt install ffmpeg            # Debian/Ubuntu
sudo pacman -S ffmpeg              # Arch

# 2. Dependências Python (na pasta do projeto)
uv sync

# 3. Processe um vídeo (coloque-o em data/raw/)
uv run python src/pipeline.py data/raw/aula01.mp4 --model small

# 4. Abra a página
cd web && python -m http.server    # depois abra http://localhost:8000
```

Na página: o vídeo com legenda, os slides detectados e a transcrição. Clicar num slide ou num trecho da transcrição leva ao instante do vídeo.

> **Prefere uma interface gráfica?** Rode `uv run --extra gui python src/studio.py` e abra <http://127.0.0.1:8000>. O FalAI Studio faz tudo pela tela: enviar vídeos, processar, rodar experimentos e ver resultados (seção 4.2).

O primeiro processamento baixa o modelo do Whisper (de ~75 MB no `tiny` a ~500 MB no `small`). Sem GPU, comece com `--model tiny` ou `base`, que são mais rápidos.

---

## 2. O que você quer fazer?

| Quero… | Comando | Seção |
|---|---|---|
| Ver um vídeo com legenda e slides na página | `src/pipeline.py <vídeo>` e `python -m http.server` em `web/` | [4.1](#41-linha-de-comando) |
| Usar tudo pela interface gráfica | `uv run --extra gui python src/studio.py` | [4.2](#42-interface-gráfica-falai-studio) |
| Só gerar a legenda (`.vtt`, `.srt`, `.txt`) de um arquivo | `src/stt.py <arquivo> --model small` | [4.3](#43-só-a-legenda) |
| Pesquisar também no texto dos slides | `src/pipeline.py <vídeo> --ocr` (exige Tesseract) | [4.1](#41-linha-de-comando) |
| Gerar resumo e tópicos com LLM | `src/pipeline.py <vídeo> --summary ollama` (exige Ollama) | [4.1](#41-linha-de-comando) |
| Medir WER e RTF dos modelos com ruído (RQ1) | `src/run_experiments.py` e `src/report.py` | [5.2](#52-stt-com-ruído-rq1) |
| Rodar os testes | `uv run pytest -q` | [3.1](#31-sem-contêiner) |

Todos os comandos `src/...` rodam com `uv run python` na frente, a partir da raiz do projeto.

---

## 3. Instalação completa

O pipeline roda em Linux, macOS ou Windows (pelo WSL2), com ou sem GPU. Os comandos de sistema (FFmpeg, Tesseract, Docker) são seus: o projeto não os executa.

**O que é obrigatório e o que é opcional**

| Componente | Para quê | Obrigatório? |
|---|---|---|
| `uv` | Python 3.12 e dependências fixadas | Sim |
| FFmpeg | extrair o áudio do vídeo | Sim |
| Tesseract com português (`por`) | ler o texto dos slides (`--ocr`, `--context`, F10) | Só para OCR |
| [Ollama](https://ollama.com) | resumo e tópicos com LLM local (F9) | Só para resumo |
| GPU NVIDIA com CUDA 12 | acelerar o Whisper | Não |

### 3.1 Sem contêiner

| Sistema | FFmpeg e Tesseract com português |
|---|---|
| Arch | `sudo pacman -S ffmpeg tesseract tesseract-data-por` |
| Debian, Ubuntu | `sudo apt install ffmpeg tesseract-ocr tesseract-ocr-por` |
| Fedora | `sudo dnf install ffmpeg tesseract tesseract-langpack-por` |
| macOS (Homebrew) | `brew install ffmpeg tesseract tesseract-lang` |
| Windows | use o WSL2 com Ubuntu e siga a linha do Ubuntu |

```bash
uv sync                  # dependências principais
uv sync --extra gui      # + FalAI Studio (interface gráfica)
uv sync --extra llm      # + SDK da Anthropic, só para usar o Claude na F9
uv run pytest -q         # os testes não baixam modelos e passam sem GPU
```

Para conferir se o Tesseract tem o português: `tesseract --list-langs` deve listar `por`.

**GPU sem contêiner:** o host precisa do driver NVIDIA e do CUDA 12 (`libcublas.so.12` e `libcudnn` 9). Sem eles, o programa usa a CPU automaticamente. Para ver o que será usado:

```bash
uv run python -c "import sys; sys.path.insert(0,'src'); import stt; print(stt.resolve_device('auto'))"
```

### 3.2 Em contêiner (Docker)

A imagem já traz FFmpeg, Tesseract com `por` e as dependências, e roda em CPU em qualquer máquina. Pré-requisito: Docker, com o seu usuário no grupo `docker`.

```bash
docker build -t falai:latest .
HOST_UID=$(id -u) HOST_GID=$(id -g) docker compose run --rm pipeline        # roda os testes
HOST_UID=$(id -u) HOST_GID=$(id -g) docker compose run --rm pipeline bash   # abre um shell no contêiner
```

Dentro do shell, use os mesmos comandos das seções 4 e 5.

**Com GPU NVIDIA (opcional):** instale o [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html) e acrescente o override do compose:

```bash
sudo nvidia-ctk runtime configure --runtime=docker && sudo systemctl restart docker
docker run --rm --gpus all nvidia/cuda:12.4.1-base-ubuntu22.04 nvidia-smi    # deve listar a sua GPU
HOST_UID=$(id -u) HOST_GID=$(id -g) docker compose -f docker-compose.yml -f docker-compose.gpu.yml run --rm pipeline bash
```

---

## 4. Processar vídeos

### 4.1 Linha de comando

```bash
uv run python src/pipeline.py data/raw/aula01.mp4 [opções]
```

| Opção | O que faz | Padrão |
|---|---|---|
| `--model tiny\|base\|small\|medium` | tamanho do Whisper: maior é mais preciso e mais lento | `small` |
| `--device auto\|cpu\|cuda` | onde roda o Whisper (seção 8.1) | `auto` |
| `--ocr` | lê o texto dos slides, para a busca da página. Exige Tesseract | desligado |
| `--summary ollama\|claude` | gera resumo e tópicos com LLM. Sem o backend disponível, o resumo é pulado e o resto segue | desligado |
| `--context G\|L\|L+F` | F10: usa o texto do slide para guiar a transcrição (seção 5.4). Exige Tesseract | desligado |
| `--vocab data/gt/terms.txt` | lista de termos técnicos para orientar o Whisper | — |
| `--no-web` | só processa, sem atualizar a página | — |

Exemplos:

```bash
uv run python src/pipeline.py data/raw/aula01.mp4 --model tiny --device cpu     # rápido, em qualquer máquina
uv run python src/pipeline.py data/raw/aula01.mp4 --ocr                         # + busca nos slides
uv run python src/pipeline.py data/raw/aula01.mp4 --summary ollama              # + resumo (rode antes: ollama pull qwen2.5:7b)
```

Depois de processar, a página mostra todos os vídeos já processados:

```bash
cd web && python -m http.server    # http://localhost:8000
```

### 4.2 Interface gráfica (FalAI Studio)

```bash
uv run --extra gui python src/studio.py              # http://127.0.0.1:8000
uv run --extra gui python src/studio.py --port 9000  # se a porta 8000 estiver ocupada
```

Telas: biblioteca e envio de vídeos, processamento, experimentos, resultados, digitação do gabarito, classificação de erros e comparação A/B. O servidor escuta só em `127.0.0.1` e não tem autenticação: não o exponha na rede. O passo a passo de cada tela está em [docs/guia_studio.md](docs/guia_studio.md).

### 4.3 Só a legenda

```bash
uv run python src/stt.py arquivo.mp4 --model small
```

Gera `.vtt`, `.srt`, `.txt` (transcrição completa) e `.json` em `data/derived/<nome>/`.

---

## 5. Rodar os experimentos

Os experimentos medem qualidade e tempo nos **trechos com gabarito humano**. Sem gabarito não há WER. A ordem é: preparar os dados, rodar a matriz, gerar o relatório.

### 5.1 Preparar os dados

Para cada vídeo `data/raw/aulaNN.mp4` (com licença anotada na seção 8.2):

1. Escolha um trecho de 2 a 3 min **que comece no início de uma frase** e registre-o em `data/gt/clips.csv` (colunas `video,start_s,dur_s`; modelo em `data/gt/clips.example.csv`).
2. Transcreva esse trecho **à mão, do zero**, em `data/gt/aulaNN.stt.txt`. Não parta da saída de um modelo: isso favoreceria esse modelo no WER.
3. Opcional: termos técnicos do trecho em `data/gt/terms.txt` (modelo em `terms.example.txt`).
4. Só para o resumo (F9): os tópicos reais em `data/gt/aulaNN.topics.txt` (modelo em `aula01.topics.example.txt`).

### 5.2 STT com ruído (RQ1)

```bash
uv run python src/run_experiments.py                    # tiny, base e small × limpo, 20, 10 e 0 dB × 3 repetições
uv run python src/run_experiments.py --models medium    # acrescenta um modelo
uv run python src/run_experiments.py --vocab            # + condição com vocabulário (terms.txt)
uv run python src/report.py                             # gera results/tables/ e results/figures/
```

- Os resultados vão para `results/raw.csv`. Execuções já registradas são puladas; use `--redo` para refazer.
- Fixe o dispositivo (`--device cpu` ou `--device cuda`) para que os tempos sejam comparáveis. O hardware usado fica em `results/hardware.json`.
- As transcrições de cada execução ficam em `data/derived/<vídeo>/stt/`, para a análise de erros.

### 5.3 Resumo por LLM (F9, opcional)

```bash
ollama pull qwen2.5:7b                                   # uma vez (~4,7 GB)
uv run python src/run_experiments.py --summaries --models tiny base small
uv run python src/eval_summaries.py prepare              # monta o pacote de avaliação às cegas
```

1. Envie `results/eval/blind/` aos avaliadores (**não** envie o `key.csv`).
2. Junte as notas em `results/eval/scores.csv`, preencha `fidelity.csv` e revise `topics.csv`.
3. Consolide e gere o relatório:

```bash
uv run python src/eval_summaries.py consolidate
uv run python src/report.py
```

Para usar o Claude (pago, só com o aval do professor): `uv sync --extra llm`, `export ANTHROPIC_API_KEY=...` e acrescente `--backend claude --confirm-paid`.

### 5.4 O slide como contexto do STT (F10, opcional)

O texto do slide na tela é passado ao Whisper para melhorar siglas e nomes técnicos. Exige Tesseract com `por`. Plano em [docs/plano_contexto_cruzado.md](docs/plano_contexto_cruzado.md); passo a passo detalhado no [guia.md](guia.md), seção 3.3.

```bash
# um vídeo
uv run python src/context.py glossary data/raw/aula01.mp4         # slides + OCR + glossário
uv run python src/pipeline.py data/raw/aula01.mp4 --context L+F   # página com STT guiado pelos slides

# a matriz (RQ6 a RQ8)
uv run python src/run_experiments.py --context B0 G P L L+F O --models tiny base small
uv run python src/context_audit.py consolidate    # depois de auditar as correções na tela Correções do Studio
uv run python src/calibration.py && uv run python src/report.py
```

Modos: `B0` sem contexto, `G` vocabulário global, `P` placebo, `L` slide local, `L+F` local com correção, `O` oráculo (usa `data/gt/terms.txt`).

---

## 6. Onde ficam os arquivos

| Pasta | Conteúdo | No git? |
|---|---|---|
| `data/raw/` | vídeos originais | Não |
| `data/gt/` | gabaritos humanos, trechos (`clips.csv`), termos e tópicos | Sim |
| `data/derived/<vídeo>/` | áudio, slides extraídos, transcrições, resumo | Não (regenerável) |
| `web/data/<vídeo>/` | cópias que a página lê | Não (regenerável) |
| `results/` | `raw.csv`, `hardware.json`, tabelas, figuras e avaliação | Sim |

---

## 7. Problemas comuns

| Sintoma | Causa e solução |
|---|---|
| Aviso de que a GPU foi vista mas não pode ser usada | Falta o CUDA 12 (`libcublas.so.12`). O programa segue em CPU. Instale o CUDA 12 ou use o Docker com GPU (seção 3.2) |
| `--device cuda` falha | Mesma causa acima. Use `--device auto` ou `cpu` |
| Erro de Tesseract ou de idioma `por` com `--ocr` ou `--context` | Instale o Tesseract com o português (seção 3.1) e confira com `tesseract --list-langs` |
| O resumo não aparece na página | O Ollama não está rodando ou falta o modelo. Rode `ollama pull qwen2.5:7b` e confirme que o serviço está ativo |
| A página abre vazia | Nenhum vídeo foi processado ainda, ou o servidor foi aberto fora de `web/`. Rode o `pipeline.py` e depois `cd web && python -m http.server` |
| Porta 8000 ocupada | `python -m http.server 9000` ou `studio.py --port 9000` |
| Processamento muito lento | Use um modelo menor (`--model tiny` ou `base`); o `medium` em CPU é lento |
| A transcrição perde o começo do trecho | O trecho começa no meio de uma frase. Ajuste `start_s` em `clips.csv` |
| Slides detectados errados | `uv run python src/extract.py <vídeo> --trace 170,215` mostra a decisão a cada amostra nesse intervalo (em segundos) |

Mais armadilhas no [guia.md](guia.md).

---

## 8. Referência

### 8.1 Hardware e escolha do dispositivo

| Item | Mínimo | Recomendado |
|---|---|---|
| CPU | 4 núcleos (x86-64 ou ARM64) | 8 ou mais |
| RAM | 8 GB | 16 GB (o `medium` pede mais) |
| Disco livre | ~5 GB (dependências e modelos `tiny` a `small`) | ~15 GB (com `medium`, Ollama e o contêiner) |
| GPU | não é obrigatória | NVIDIA com CUDA 12 e 6 GB de VRAM ou mais |

A opção `--device` vale para `stt.py`, `pipeline.py`, `run_experiments.py` e `context_stt.py`:

| `--device` | Comportamento |
|---|---|
| `auto` (padrão) | GPU (CUDA, `float16`) se houver GPU NVIDIA e o CUDA 12 carregar; senão CPU (`int8`) |
| `cpu` | força a CPU. Funciona em qualquer máquina |
| `cuda` | força a GPU. Falha sem CUDA 12 |

O dispositivo muda só o **tempo**: modelos e parâmetros (`language="pt"`, `beam_size=5`, `vad_filter=True`) são os mesmos. O RTF só é comparável na mesma máquina e no mesmo dispositivo. O OCR e a extração de slides não usam GPU.

### 8.2 Licença dos vídeos

| Vídeo | Origem | Licença | Situação |
|---|---|---|---|
| Módulo 1 (15 aulas) | a confirmar | a confirmar | **Pendente.** Não usar até anotar a licença |
| `economia do dia cb/` (15 vídeos de um curso comercial, plataforma Voomp Play) | curso comercial | **sem licença** | **Só banco de testes local** ([docs/decisoes.md](docs/decisoes.md), D20): fora do git, do Docker, do artigo e dos slides |

Os vídeos não entram no git, na imagem Docker nem no contexto de build (`.gitignore` e `.dockerignore`).

### 8.3 Regras de transcrição do gabarito

**Pendente.** A equipe define **antes** de transcrever: números (por extenso ou algarismos), hesitações ("é…", "né"), siglas e palavras cortadas. A normalização do código (`metrics.norm`) já ignora caixa e pontuação e mantém os acentos.

### 8.4 Estado do projeto

Prontos e testados (com dados sintéticos e dublês dos modelos): STT, degradação, métricas, experimentos da RQ1, relatório, página da demo, F9 (resumo) e F10 (slide como contexto).

Faltam: rodar o OCR de verdade (exige Tesseract com `por` na máquina de execução), a matriz de OCR (RQ2) e os dados reais (vídeos com licença e gabaritos humanos).

### 8.5 Como funciona

```
Vídeo ─► FFmpeg (16 kHz mono) ─► Whisper (STT) ─► .vtt / .txt ─────────┐
  │              └─ ruído (SNR 20/10/0 dB) ─► WER, RTF ─► results/raw.csv ─► tabelas e figuras
  ├─► slides completos (OpenCV, com painel) ─► OCR ─► slides.json ─► glossário ─► STT com contexto (F10) ┤
  └─► transcrição ─► LLM (Ollama ou Claude) ─► resumo + capítulos ────────┴─► página (web/)
```

### 8.6 Estrutura do código

```
src/pipeline.py          um vídeo de ponta a ponta + pacote da página
src/studio.py            FalAI Studio (GUI; web/studio.html)
src/stt.py               faster-whisper (com hotwords), legendas (.vtt/.srt) e texto
src/extract.py           áudio, recorte, slides completos (com painel) e keyframes
src/ocr.py               OCR dos slides (Tesseract; EasyOCR opcional)
src/degrade.py           ruído e degradação de imagem
src/metrics.py           WER, CER, precisão/recall, RTF, acerto de termos
src/run_experiments.py   matriz de experimentos -> results/raw.csv
src/report.py            tabelas e figuras a partir do CSV
src/summarize.py         F9: resumo por LLM (Ollama ou Claude) e capítulos
src/eval_summaries.py    F9: avaliação às cegas dos resumos
src/context.py           F10: glossário por slide e plano de intervalos
src/context_stt.py       F10: STT com o slide como contexto
src/context_fix.py       F10: correção de siglas e nomes com gate
src/context_audit.py     F10: auditoria das correções -> raw.csv
src/calibration.py       F10: calibração da confiança do Whisper
src/eval_slides.py       F10: extrator de slides × gabarito de tempo
web/index.html           página da demo
tests/                   testes de fumaça e unitários (sem rede, sem modelos)
artigo/                  esqueleto do artigo
docs/decisoes.md         histórico de decisões
Dockerfile, docker-compose*.yml   imagem e serviço (CPU; override opcional para GPU)
pyproject.toml, uv.lock  dependências fixadas
```

**Dependências:** versões fixadas em `pyproject.toml` e travadas em `uv.lock`. Para atualizar uma biblioteca, edite a versão no `pyproject.toml` e rode `uv lock`. O EasyOCR fica de fora até a etapa 3 (traz o PyTorch).

**Documentação do projeto:** plano completo em [CLAUDE.md](CLAUDE.md), mapa do código e contratos em [guia.md](guia.md), decisões em [docs/decisoes.md](docs/decisoes.md).
