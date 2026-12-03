# Guia do FalAI Studio

O FalAI Studio é a interface gráfica do projeto. Pela tela dá para enviar vídeos, processá-los, montar o gabarito, rodar os experimentos e analisar os resultados, sem usar o terminal. Cada ação da tela corresponde a um comando de terminal, que a própria tela mostra.

## Como abrir

Na raiz do projeto:

```bash
uv run --extra gui python src/studio.py              # abre em http://127.0.0.1:8000
uv run --extra gui python src/studio.py --port 9000  # se a porta 8000 estiver ocupada
```

Abra o endereço no navegador. O servidor só aceita conexões da própria máquina e não tem senha: não o exponha na rede.

No topo ficam as abas e dois indicadores: a **fila de trabalhos** (o que está rodando) e o **dispositivo** detectado (GPU ou CPU). Se a página parecer desatualizada depois de uma mudança no código, recarregue com `Ctrl+Shift+R`.

## Fluxo recomendado

Para tirar um número de um vídeo novo, a ordem é:

1. **Vídeos**: enviar o vídeo.
2. **Processar**: gerar a legenda e os slides, e conferir no Visualizador que funciona.
3. **Gabarito**: escolher um trecho de 2 a 3 min e transcrevê-lo à mão.
4. **Experimentos**: rodar a matriz de modelos × condições de ruído.
5. **Resultados**: ver WER, CER e RTF e gerar as figuras do artigo.
6. **Erros**: classificar os erros por tipo, para a discussão do artigo.
7. **A/B**: preparar a comparação limpo × ruído para a demo.

A aba **Correções** só é usada no experimento F10 (o slide como contexto).

---

## Vídeos

A biblioteca de vídeos do projeto (`data/raw/`).

**Enviar um vídeo.** Arraste o arquivo para a área tracejada ou clique nela para escolher (.mp4, .mkv, .webm ou .mov, até 4 GB). Aparece um campo de **licença/origem**, que é opcional. Se for preenchido, fica registrado em `data/raw/licenses.json`. Clique em **Enviar**. Um vídeo com o mesmo nome de um já existente é recusado.

**Cartões da biblioteca.** Cada vídeo mostra o tamanho, a licença (se houver) e selos do que já foi feito:

| Selo | Aceso quando |
|---|---|
| STT | existe a transcrição do vídeo inteiro |
| Slides | os keyframes dos slides foram extraídos |
| OCR | o texto dos slides foi lido (precisa do Tesseract) |
| Resumo | existe resumo por LLM |
| Trecho | o trecho com gabarito foi escolhido |
| Gabarito | a transcrição humana do trecho foi salva |

Botões: **Abrir ↗** abre o vídeo no Visualizador (só depois de processado), **Gabarito** leva à aba Gabarito com o vídeo escolhido e **Processar** leva à aba Processar com o vídeo já selecionado.

## Processar

Roda o pipeline completo num vídeo: transcrição, legenda, extração de slides e, se você pedir, OCR, contexto e resumo. No fim, monta o pacote do Visualizador em `web/data/`. Passe o mouse sobre cada campo para ver uma dica.

| Campo | O que escolher |
|---|---|
| Vídeo | o vídeo a processar |
| Modelo de STT | `tiny` é rápido e erra mais; `small` e `medium` erram menos e são mais lentos |
| Dispositivo | `auto` usa a GPU NVIDIA se houver, senão a CPU. Muda o tempo, não o texto |
| Slides | **Slide completo** (padrão) espera o slide terminar de montar e dá OCR melhor; **Baseline por diferença** é mais simples |
| Contexto dos slides (F10) | sem contexto (padrão), **L**, **L+F**, **G** ou **só OCR**. Precisa do Tesseract com português |
| Vocabulário (I5) | lista de termos técnicos passada ao Whisper como dica |
| Resumo (F9) | Ollama (local, grátis) ou Claude API (paga; pede confirmação de custo) |
| Modelo do LLM | vazio usa o padrão do backend |
| Intervalo (s) | de quanto em quanto tempo os quadros são analisados para achar slides |

Abaixo do formulário aparece o **comando equivalente** de terminal. Clique em **Processar**. O progresso mostra a etapa atual (STT, Slides, Keyframes, OCR, Resumo, Demo) e o log ao vivo.

**Fila de trabalhos.** Roda um trabalho por vez, porque a GPU é uma só. A fila fica na memória do servidor e some se ele for reiniciado. O processamento de um vídeo não pode ser interrompido no meio.

O resultado do processamento serve para a demo. Os números do artigo vêm da aba Experimentos.

## Gabarito

Onde se cria a referência humana que os experimentos usam para calcular o WER. Sem gabarito, o vídeo não entra nos experimentos de STT.

Escolha o vídeo na lista à esquerda e siga as duas etapas:

**1. Trecho com gabarito.** Toque o vídeo e pare no **início de uma frase**: um corte no meio da frase faz o Whisper apagar o começo. Clique em **Usar posição atual como início** (ou digite o início em segundos) e ajuste a **duração**, de preferência 120 a 180 s. Confira com **Ouvir o trecho** e clique em **Salvar trecho**. Isso grava `data/gt/clips.csv`.

**2. Transcrição humana.** Se aparecer o aviso de áudio, clique em **Gerar áudio do trecho**. Ouça e digite o que é falado, seguindo as regras de transcrição do README (números, hesitações, siglas). Caixa e pontuação não contam no WER. Clique em **Salvar gabarito** para gravar `data/gt/<vídeo>.stt.txt`.

Atalhos: `Esc` toca ou pausa, `Alt+←` e `Alt+→` voltam ou avançam 3 s, `Ctrl+S` salva. A velocidade pode cair para 0,75×. O texto não salvo fica guardado como rascunho no navegador.

**Importante.** A transcrição é feita do zero, ouvindo o áudio. A tela não mostra a saída de nenhum modelo de propósito: corrigir a saída de um modelo enviesaria o WER a favor dele. Um trecho de 2 a 3 min leva de 15 a 20 min para transcrever.

Se você mudar o trecho ou o gabarito de um vídeo que já tem resultados, a tela avisa: os números antigos foram calculados com a referência anterior. Rode os experimentos de novo com **refazer**.

## Experimentos

Monta e roda a matriz de testes. Os resultados vão para `results/raw.csv`, a única fonte dos números do artigo.

**1. Escolha o experimento:**

- **RQ1: STT × ruído.** Compara modelos do Whisper no áudio limpo e com ruído branco de 20, 10 e 0 dB. É o experimento principal.
- **F10: o slide como contexto.** Compara contextos (B0 sem contexto, G, P placebo, L, L+F, O oráculo). Também exige o glossário de cada vídeo. O contexto P precisa do glossário de pelo menos 2 vídeos e o O precisa de `data/gt/terms.txt`.
- **F9: resumo por LLM.** Usa os vídeos inteiros e não precisa de gabarito.

**2. Marque** os modelos de STT e as condições do áudio.

**3. Ajuste as opções:**

| Opção | Efeito |
|---|---|
| Repetições | 3 é o padrão do protocolo de tempo (2 para resumos) |
| Dispositivo | use o mesmo em todas as rodadas de uma comparação |
| `limpo_vocab` | acrescenta a condição com o vocabulário da disciplina (exige `data/gt/terms.txt`) |
| Sem o filtro de alucinações | gera resultados com o sufixo `-semfiltro`, para comparar |
| Refazer | roda de novo o que já está no `raw.csv` |
| Backend e modelo do LLM | só no F9; a Claude API pede confirmação de custo |

**4. Leia o painel Plano.** Ele se atualiza enquanto você mexe no formulário e mostra:

- quantas combinações faltam e quantas transcrições serão feitas;
- os vídeos que entram e os que serão pulados (sem gabarito ou sem glossário);
- avisos em amarelo com o que está faltando;
- o comando de terminal equivalente.

**5. Clique em Rodar.** O progresso aparece embaixo. Interromper é seguro: na próxima vez, o que já está no `raw.csv` é pulado. No fim, **Ver resultados** leva à aba Resultados.

Se o botão estiver desativado, o motivo aparece no Plano. O mais comum é a falta de trecho e gabarito (aba Gabarito).

## Resultados

Mostra os números de `results/raw.csv` como média ± desvio-padrão, com o número de execuções (n). Repetições refeitas valem pela última execução.

No topo dá para filtrar por **vídeo**, trocar a **métrica** (WER ou CER) e **Recarregar**.

| Painel | O que mostra |
|---|---|
| Robustez ao ruído | uma linha por modelo: erro em cada condição de ruído |
| Qualidade × custo | um ponto por modelo no áudio limpo: erro × RTF (RTF < 1 é mais rápido que o tempo real) |
| Erro por modelo e condição | a tabela completa |
| Tempo de inferência | tempo e RTF por modelo |
| Hardware | a máquina usada, que vai no artigo |
| Acerto de termos técnicos (I5) | só aparece se a condição `limpo_vocab` foi rodada |
| Resumos (F9) | só aparece se o F9 foi rodado |
| O slide como contexto (F10) | só aparece se o F10 foi rodado |

**Gerar tabelas e figuras (report.py)** produz as figuras e tabelas do artigo em `results/figures/` e `results/tables/`, que aparecem na galeria no fim da página.

Seis vídeos são uma amostra pequena: tenha cautela nas conclusões.

## Erros

A análise de erros que o artigo precisa ter. Mostra, palavra por palavra, onde a transcrição de um modelo difere do gabarito, e permite classificar cada erro.

Escolha a **hipótese** (vídeo · modelo · condição). Só aparecem as que os experimentos gravaram, para vídeos com gabarito. O texto aparece com as diferenças marcadas:

- **S (substituição)**: a palavra do gabarito foi trocada por outra;
- **D (remoção)**: a palavra do gabarito sumiu;
- **I (inserção)**: o modelo escreveu uma palavra que não foi dita.

Clique num erro e escolha a categoria no painel à direita: nome próprio, sigla, número, termo técnico, sotaque, ruído, hesitação, normalização, alucinação ou outro. As classificações vão para `results/erros.csv`, e o `report.py` monta a tabela de erros a partir dele.

Atalhos: `J` e `K` vão ao próximo ou ao anterior, `N` vai ao próximo sem categoria, `1` a `9` e `0` escolhem a categoria, `Del` limpa.

O quadro **Erros classificados por modelo**, no fim, conta quantos trechos foram classificados em cada categoria. É uma contagem, não uma taxa.

## A/B

Compara o mesmo trecho em duas condições, por exemplo limpo e 0 dB. Feita para a demo da apresentação.

Escolha o **vídeo**, o **modelo** e as **condições A e B**. Cada lado mostra a legenda sincronizada e o WER e CER daquela condição. **Alternar A/B na mesma posição** (ou a tecla `A`) troca o áudio sem perder o ponto. Clicar numa fala salta para ela.

Só funciona depois de rodar a RQ1 na aba Experimentos.

## Correções (F10)

Só é usada no experimento F10. Na condição L+F, o sistema troca siglas e nomes de baixa confiança pelo termo do slide visível. Esta aba é a auditoria humana dessas trocas.

Cada troca aparece como uma pergunta, com a frase antes e depois e o áudio do trecho: **ouvindo o áudio**, o termo do slide é o que foi dito? Marque **certa**, **errada** ou **não sei**. Não vale marcar sem ouvir.

Atalhos: `1` certa, `2` errada, `3` não sei, `←` e `→` navegam, `R` ouve o trecho. O filtro **Mostrar** alterna entre só as pendentes e todas.

Depois de auditar, leve as marcações para o `raw.csv` pelo terminal:

```bash
uv run python src/context_audit.py consolidate
```

Isso grava a métrica `precisao_correcoes` (certas ÷ (certas + erradas)) de cada vídeo e condição.

## Visualizador ↗

O link no fim do menu abre o player do projeto em outra aba: vídeo com a legenda, busca na transcrição e painel de slides clicável. Mostra os vídeos processados na aba Processar e é o que se usa na demo.

---

## Problemas comuns

| Sintoma | Causa e solução |
|---|---|
| Plano com 0 combinações e aviso sobre `clips.csv` | Falta trecho e gabarito: use a aba Gabarito |
| Vídeo listado como "sem gabarito (pulado)" | O trecho existe, mas a transcrição não foi salva |
| Selo OCR apagado depois de processar | O Tesseract com português não está instalado (README, seção 3) |
| Erros e A/B vazios | Ainda não rodou a RQ1 em Experimentos |
| Página desatualizada | Recarregue com `Ctrl+Shift+R` |
| Porta 8000 ocupada | Rode com `--port 9000` |

**Idioma.** O STT roda com o português fixo. Vídeos em outro idioma processam, mas o WER deles não serve para o artigo.
