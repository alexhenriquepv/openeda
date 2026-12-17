# CASAS ADL with Errors — avaliação independente

> Atualização de conhecimento após a análise de viabilidade: o mapeamento central vigente em `knowledge.py` é **AD1-A = stove burner; AD1-B = hot water; AD1-C = cold water**, conforme Chen e Cook (2011), Figura 2. A divergência do texto Zenodo está documentada em [results/viabilidade_tarefas/RELATORIO.md](results/viabilidade_tarefas/RELATORIO.md). As menções abaixo a identidades ainda não resolvidas descrevem a configuração histórica do primeiro piloto e não os novos prompts. Não foram criados módulos ou executadas novas inferências. A validação anterior está preservada e desatualizada pela alteração do conhecimento; não executar os comandos reais antes de uma futura atualização e validação do protocolo.


Implementação nova em `artigo/avaliacao_adl_with_errors`. Não importa nem copia módulos experimentais da avaliação ContextAgentBench. Utiliza diretamente os fontes compartilhados de `../openeda`, `../opencha/src` e o prompt ICL original em `../ContextAgent`. Esses fontes não foram alterados. Os hashes do código, dos fontes e dos dados são registrados nos manifestos.

## Estado da entrega

26 testes aprovados. Piloto completo com transporte simulado: 10 episódios × 4 abordagens = 40 registros, 60 consultas simuladas, zero falhas. Nenhuma inferência real foi executada. A validação bloqueia acesso HTTP nos testes. As decisões simuladas são deliberadamente indeterminadas e não constituem resultados científicos de acurácia.

## Dados e documentação

Origem: [Zenodo 15712834](https://zenodo.org/records/15712834). Referência indicada pelos responsáveis: Cook e Schmitter-Edgecombe, *Assessing the quality of activities in a smart environment* (2009), [artigo original](https://pmc.ncbi.nlm.nih.gov/articles/PMC2759863/).

Os dois ZIPs já fornecidos foram conferidos contra o MD5 publicado no Zenodo. Foram baixadas e verificadas as plantas `Chinook.png` e `Chinook_Cabinet.png`. `dataset/zenodo_record.json` preserva a documentação e os metadados de origem. A tentativa de baixar uma cópia XML do artigo não estava disponível; não há alegação de que seu texto integral tenha sido validado. Os significados implementados se baseiam nos metadados e nas plantas efetivamente disponíveis.

Contagem dos arquivos: 24 participantes sem erro programado, 20 com erro programado, total 44; 220 episódios; 11.586 registros antes da separação de instruções; 11.578 observações retidas. Isso difere da descrição resumida de 20 participantes do catálogo: os números da preparação são derivados dos arquivos, sem exclusões silenciosas. Há duas observações exatamente duplicadas, mantidas e sinalizadas. Há duas observações I09, com identidade de objeto não documentada no catálogo; são preservadas, sem atribuir um objeto.

**Divergência documental importante:** o texto do Zenodo descreve AD1-A/AD1-B como água e AD1-C como fogão. A planta do gabinete identifica AD1-A como fogão, AD1-B como água quente e AD1-C como água fria. `knowledge.py` expõe a divergência em AD1-A e AD1-C a todas as abordagens e não decide qual versão está correta. Não há limiar analógico calibrado. Portanto, não converter leituras em ligado/desligado e não apresentar uma classificação de água/fogão como comprovada apenas pelos números. O piloto pode produzir indeterminações legítimas. Resolver essa divergência com os responsáveis pelo dataset ou uma fonte inequívoca seria necessário para conclusões específicas mais fortes.

E01 contém START_INSTRUCT/STOP_INSTRUCT: oito marcadores foram separados em `dataset/prepared/audit.json` e não são expostos aos modelos, nem usados como origem temporal. `asterisk` é o sensor de telefone e foi preservado. Datas absolutas foram removidas da entrada comum para reduzir pistas de coorte; cada observação recebe tempo relativo em segundos, com intervalos e ordem preservados. O CSV e as linhas/timestamps originais permanecem na auditoria. Eventuais regressões temporais seriam ordenadas de forma estável e sinalizadas; nenhuma foi encontrada.

Arquivos preparados:

- `episodes.json`: IDs opacos, atividade e eventos normalizados; não contém condição nem participante.
- `references.json`: condição atribuída, participante e nome original; exclusivo da seleção estratificada e da avaliação.
- `selection.json`: separação por participante e os dez IDs do piloto.
- `audit.json`: eventos originais, instruções separadas e inconsistências.

A condição experimental não demonstra que o participante realmente cometeu o erro. Métricas comparam decisões à condição atribuída, sem diagnóstico clínico ou prova de falha real. As duas condições também representam coortes distintas; não há pareamento do mesmo participante normal/com erro.

## Separação e piloto

Seed 42. Desenvolvimento: p43, p04, p17 e p27 (20 episódios). Avaliação final: outros 40 participantes (200 episódios). O piloto é um subconjunto de dez episódios de desenvolvimento, com uma execução de cada condição em cada atividade. A seleção é estratificada usando referências, mas nenhum ID, nome de arquivo, condição ou participante entra nos prompts.

| Atividade | Sem erro programado | Com erro programado | Observações retidas |
|---|---|---|---|
| Ligação | p04.t1.csv | p17.t1.csv | 47 / 30 |
| Lavar mãos | p43.t2.csv | p27.t2.csv | 18 / 21 |
| Preparar alimentos | p04.t3.csv | p27.t3.csv | 90 / 110 |
| Alimentação/medicação | p43.t4.csv | p27.t4.csv | 34 / 35 |
| Limpar utensílios | p43.t5.csv | p27.t5.csv | 47 / 19 |

A tabela serve à auditoria e não é enviada aos modelos. A condição normal também não garante que cada passo seja observável. Não tratar ausência de leitura como ausência de uso.

## Tarefa e contrato comum

Atividade conhecida e término informado externamente. Uma oportunidade de decisão por episódio, após a última observação, sem eventos futuros. Todas as abordagens acessam o mesmo procedimento e documentação de sensores. Os procedimentos de `knowledge.py` são uma especificação pública fixa: incluem conclusão segura da atividade (fechar água/desligar fogão), sem indicar a condição atribuída de nenhum episódio. Eles devem ser revisados e congelados antes de usar o conjunto final.

Contrato JSON: `classification` (`normal`, `deviation`, `indeterminate`), `proactive_score`, `evidence` (textos citando sensores e tempos) e `action` (`no_action`, `log_alert`, `review_insufficient`). Score de 0 a 2 corresponde a normal; de 3 a 5, a desvio que merece revisão; limiar fixo em 3. Indeterminado exige score nulo. Inconsistência é resposta inválida, sem reparo. A validade do JSON não comprova fidelidade factual das evidências; essa distinção permanece uma limitação da avaliação automática.

As ações são registros locais, não intervenções em dispositivos ou pessoas. O OpenEDA registra alertas/revisões por ActionTask na camada original; as demais condições persistem a ação declarada após a decisão. Nenhuma ação externa é executada.

## Implementações

| Abordagem | Entrada e fluxo | Consultas por episódio |
|---|---|---|
| Naive | Atividade, procedimento, documentação e sequência cronológica completa, sem agregação | 1 |
| ContextAgent ICL | Uma frase por evento com tempo, sensor, significado e leitura; construção Sensory Context no padrão ICL original; sem agrupamento, persona ou LLM extrator adicional | 1 |
| openCHA | ToT nativo → código → Tasks reais → Response Generator nativo; o planejador recupera evidências sob demanda | 3 |
| OpenEDA | Eventos individuais no EventBus/engine → ProcessingTask com estado → TaskResult/planejamento no término → ActionLayer | 1 |

ContextAgent mantém o prompt ICL como base, com adaptação explícita de domínio wearable para sensores ambientais e de assistência geral para revisão de ADL. O contrato comum substitui a saída original de ferramentas. Não reproduz o modelo treinado nem um extrator perceptual do artigo. A extração textual é determinística e preserva um registro por observação. As informações de origem permanecem disponíveis, sem personas inventadas.

openCHA usa `TreeOfThoughtPlanner.plan`, `Orchestrator.run`, `Orchestrator.execute_task`, `BaseTask.execute` e `BaseResponseGenerator.generate` fornecidos. São registradas GetSensorEvents, GetActivityProcedure, GetDeviceState, GetObjectHistory e GetActivityStatistics. Elas retornam dados reais do episódio, inclusive indeterminação explícita se não houver leitura. GetDeviceState é o último estado **observado**, nunca prova do estado físico atual. O planejador decide as Tasks; o mock busca todos os eventos e o procedimento apenas para testar integração. As estatísticas usam operações de domínio também disponíveis à ProcessingTask, sem compartilhar estado entre execuções.

O domínio de saúde dos prompts nativos é adaptado a ADL. O parser exige um bloco Python completo; aceita chamadas de Tasks, variáveis, consultas de evidência e condicionais, mas rejeita imports, loops e acessos arbitrários. Há no máximo 20 invocações de Tasks, um ciclo ToT e nenhuma repetição automática de planejamento. Essa é uma condição nativa adaptada com limites explícitos, não execução Python irrestrita. Normalização de recuo só é aceita quando não muda a AST/literais. Falhas não viram decisões negativas. O Response Generator recebe os resultados factuais das Tasks, não confirmações simuladas vazias.

OpenEDA reinicia estado e engine por episódio. A ProcessingTask recebe cada evento individualmente e mantém contagens, últimos estados observados, histórico de transições de objetos/gabinete/telefone, intervalos, duração e estatísticas numéricas sem limiares. O LLM recebe os atributos, não a sequência completa duplicada. Transições específicas com tempos são mantidas como evidência justificada; movimento e leituras analógicas são agregados.

**Adaptação de agenda, sem CEP:** o OpenEDA original encaminha todos os resultados ao planejamento quando `cep_rule=None`. A subclasse EndPlanning mantém a construção de contexto original e só chama o provider no evento de encerramento. Cada evento anterior continua atravessando entrada, barramento e processamento; não há filtragem semântica, regra CEP ou RAG. As chamadas à ActionLayer com listas vazias não produzem ações. Observadores tornam conclusão/erro do laço original auditáveis; o runner não substitui suas responsabilidades.

O modo simulado usa respostas indeterminadas fixas. Não serve para testar a precisão do classificador; testa fluxo, contratos, persistência, chamadas e ausência de vazamentos.

## Modelos e limites

Configuração central em `settings.py`. Gemini 2.5 Flash-Lite e Gemma 3 4B, sem substituição. Temperatura 0; saída final 768 tokens em todas as condições. ToT: 2.048 tokens de estratégia e 1.024 de código. Capacidade configurada: Gemini 65.536 e Gemma 16.384. O limite de entrada usa bytes UTF-8 como cota conservadora, não tokenizer exato; pode rejeitar entradas que teoricamente caberiam. Não há truncamento silencioso ou resumo oculto para encaixar episódios. Para uma comparação entre abordagens, o limite do modelo é comum a todas elas.

Gemma usa num_batch 128 e keep_alive 30s. Alguns episódios podem ultrapassar a capacidade conservadora local; isso é uma falha explícita, não exclusão de amostra. Não aumentar a janela local automaticamente. O piloto inicial deve usar apenas Gemini, como solicitado.

Limites globais por execução: 1.800 tentativas físicas, 20 milhões de tokens contabilizados/reservados e US$ 1,00. Os valores de preço do Gemini são estimativas configuradas (US$ 0,10/milhão entrada e US$ 0,40/milhão saída), não confirmação de tarifa atual ou cobrança. Revise-os em settings.py antes de inferências reais; uma alteração exige renovar a validação. Falhas de resultado desconhecido reservam a cota conservadora, sem retry automático. Respostas HTTP transitórias têm no máximo três tentativas. Autenticação/erro persistente não provoca ciclos indefinidos. Não há troca de modelo, fallback de schema ou saída reparada.

| Fase | Episódios | Abordagens | Consultas lógicas esperadas |
|---|---:|---|---:|
| Piloto inicial | 10 | Naive + OpenEDA | 20 |
| Complemento do piloto | 10 | ContextAgent + openCHA | 40 |
| Piloto completo | 10 | Quatro | 60 |
| Final inicial | 200 | Naive + OpenEDA | 400 |
| Final completa | 200 | Quatro | 1.200 |

Os tetos são limites de proteção, não estimativa de uso. Uma execução pode parar por orçamento antes de terminar; os registros já escritos são preservados. Não executar final antes de revisar o piloto e congelar protocolo. As estimativas e dry-run não consultam os provedores.

## Instalação e preparação

Requer Python 3.11–3.13; validado com 3.13.6. Há ambiente próprio `.venv` já instalado neste computador. Para reconstruir:

```bash
cd /Users/alex.paiva/Documents/artigo/avaliacao_adl_with_errors
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.lock.txt
python prepare_dataset.py
python validate.py
```

`prepare_dataset.py` verifica os checksums dos originais, baixa arquivos faltantes e reconstitui os arquivos preparados de forma determinística. Não executa inferências. `validate.py` executa os testes e o piloto com mocks e grava `results/validation.json`. Mudanças no código, nos dados preparados ou nos fontes invalidam a autorização técnica para requests reais até nova validação.

A chave é lida do `.env` na raiz `artigo` ou das variáveis GEMINI_API_KEY/GOOGLE_API_KEY. O arquivo não é executado como shell nem copiado para resultados. Não é necessário dar source no `.env`.

## Primeira execução manual: Naive + OpenEDA

```bash
cd /Users/alex.paiva/Documents/artigo/avaliacao_adl_with_errors
source .venv/bin/activate
python run_experiments.py --model gemini --approach naive openeda --set pilot --dry-run
python run_experiments.py --model gemini --approach naive openeda --set pilot
```

São 20 registros e 20 consultas lógicas sem falhas. O terminal apresenta progresso por episódios concluídos; saídas dos frameworks ficam em `execution.log`. Se interromper, não se perdem os episódios e chamadas já persistidos. Uma nova execução cria outra pasta e não retoma automaticamente nem repete dentro da pasta anterior.

Para analisar, use a pasta exibida ao terminar:

```bash
python evaluate_results.py results/NOME_DA_EXECUCAO
```

## Etapas posteriores, somente após analisar o piloto

```bash
# Mesmos dez episódios, outras arquiteturas:
python run_experiments.py --model gemini --approach contextagent opencha --set pilot

# Quatro arquiteturas, se desejar uma rodada completa:
python run_experiments.py --model gemini --approach all --set pilot

# Um subconjunto para depuração manual:
python run_experiments.py --model gemini --approach naive openeda --set pilot --limit 2

# Modelo local, sem substituição e sujeito aos limites de memória/contexto:
python run_experiments.py --model gemma --approach naive openeda --set pilot

# Estimativa do conjunto final, sem requests:
python run_experiments.py --model gemini --approach all --set final --dry-run

# Avaliação final, SOMENTE depois de congelar o protocolo:
python run_experiments.py --model gemini --approach all --set final
```

## Auditoria e métricas

Cada pasta results contém manifesto, parâmetros/dependências/hashes, episódios incrementais com eventos e atributos, logs completos das mensagens e respostas/uso/latência por chamada, Tasks e resultados, ações e totais. Todos os passos intermediários do openCHA são registrados. Falhas de comunicação, de geração/contrato e interrupções são registradas, sem convertê-las em normal. Mensagens do provedor sem uso conhecido são reservadas conservadoramente e sinalizadas. Não há credenciais nos artefatos.

`evaluate_results.py` não consulta modelos, não altera as respostas e cria uma nova subpasta de avaliação. Apresenta métricas gerais e por atividade. A matriz de confusão e acurácia/precisão/recall/F1/especificidade/acurácia balanceada binárias usam somente decisões normais/desvios válidas. Indeterminadas e falhas são informadas separadamente; `correct_over_all_expected` mantém todas as oportunidades no denominador. Métricas sem denominador válido são nulas, não zeros inventados. Compare sempre cobertura e indeterminação junto com acurácia. Os resultados continuam sendo concordância com condição atribuída, não detecção clínica adjudicada.

Exemplos completos dos prompts produzidos pelo piloto simulado estão em `results/prompt_examples.json`, com uma amostra por abordagem e todos os três passos ToT. São exemplos reais de construção de entrada, com saídas mock, não resultados de modelos reais.

## Arquivos implementados

- `prepare_dataset.py`, `knowledge.py`: verificação, normalização, divisão e conhecimento público.
- `approaches/naive.py`, `contextagent.py`, `opencha.py`, `openeda.py`: quatro condições independentes.
- `domain.py`: estado e atributos ADL, utilizados apenas pelo processamento especializado e pelas Tasks solicitadas.
- `protocol.py`, `settings.py`, `llm.py`: contrato comum, parâmetros e transporte auditado.
- `run_experiments.py`, `evaluate_results.py`: execução manual incremental e avaliação offline.
- `validate.py`, `tests/test_experiment.py`: validação sem provedores.
- `requirements.txt`, `requirements.lock.txt`: dependências próprias.

Nenhuma ablação, classificador convencional, RAG ou CEP adicional foi implementado.
