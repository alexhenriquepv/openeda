# OpenEDA — Avaliação Experimental em CASAS ADL with Errors

Projeto experimental para avaliar a arquitetura **OpenEDA** sobre dados sensoriais brutos de ambientes inteligentes (*Human Activity Recognition* — HAR episódico orientado a ações), comparando abordagens baseadas em LLM, baselines convencionais, ablação de processamento especializado e agrupamento por CEP.

---

## 1. Objetivo da avaliação experimental

Investigar empiricamente a hipótese central do **OpenEDA**: separar o processamento contínuo e especializado de eventos da tomada de decisão apoiada por LLM, avaliando:

1. **Comparação arquitetural:** `Naive`, `ContextAgent` (adaptado), `openCHA` e `OpenEDA`;
2. **Baselines convencionais (não-LLM):** `Determinístico`, `Naive Bayes` discreto e `Markov Model` (baseados em Cook e Schmitter-Edgecombe, 2009);
3. **Ablação do processamento especializado:** `OpenEDA` (com `ADLState`) vs. `OpenEDA-NoSP` (observações cronológicas sem atributos derivados);
4. **Contribuição complementar do CEP:** `OpenEDA-NoCEP` (`cep_rule = None`, inferência a cada evento) vs. `OpenEDA-CEP` (`ADLEvidenceCEPRule` via `CEPEngine`).

---

## 2. Dataset e divisão experimental

- **Dataset:** CASAS ADL with Errors ([Zenodo 15712834](https://zenodo.org/records/15712834); Cook e Schmitter-Edgecombe, [PMC2759863](https://pmc.ncbi.nlm.nih.gov/articles/PMC2759863/)): 44 participantes, 220 episódios pré-segmentados, 5 atividades (`making_phone_call`, `washing_hands`, `preparing_food`, `eating_and_medication`, `cleaning_utensils`).
- **Mapeamento analógico documentado (`knowledge.ANALOG_MAPPING`):** `AD1-A` = stove burner, `AD1-B` = hot water, `AD1-C` = cold water (Chen & Cook, 2011).
- **Divisão preservando separação por participante (`dataset/prepared/selection.json`):**
  - `development` (`pilot`): **20 episódios** (4 participantes: `p04`, `p17`, `p27`, `p43`; 4 episódios por classe), usados para desenvolvimento, calibração e treinamento dos baselines convencionais;
  - `final`: **200 episódios** (40 participantes restantes; 40 episódios por classe), mantidos isolados para avaliação final;
  - `diagnostic`: subconjunto reprodutível de **5 episódios** de `development` (1 por atividade) para verificações rápidas.
- **Ordem e isolamento de privacidade:** `protocol.public_episode` entrega apenas `events` (`t`, `sensor`, `value`) com tempos relativos; a apresentação usa seed fixa `42`. Metadados privados (`participant`, `condition`, `original_id`, `activity`) ficam fora dos prompts.

---

## 3. Protocolo vigente e catálogo de ações (`har-actions-direct-v3`)

Cada episódio pertence obrigatoriamente a uma das cinco atividades candidatas. Todos os modelos devem escolher exatamente uma ação local sem argumentos (`arguments: {}`), com 1 a 2 evidências de até 15 palavras cada:

| Ação local (`actions.py`) | Classe HAR correspondente |
|---|---|
| `RegisterPhoneCall` | `making_phone_call` |
| `RegisterHandWashing` | `washing_hands` |
| `RegisterCooking` | `preparing_food` |
| `RegisterEatingAndMedication` | `eating_and_medication` |
| `RegisterCleaning` | `cleaning_utensils` |

A execução local grava uma única vez por episódio em `activity_registry.jsonl` ao encerramento. Nos experimentos em fluxo contínuo (`openeda_nocep` e `openeda_cep`), decisões intermediárias são registradas em `intermediate_decisions`, e a gravação efetiva ocorre somente no encerramento (`DeferredAction`).

---

## 4. Modelos de linguagem e parâmetros (`settings.py`)

| Chave | Provedor / Modelo | Temperatura | Janela configurada | Saída máx. | Tetos globais padrão |
|---|---|---:|---:|---:|---|
| `gemini` *(executado)* | Gemini API (`gemini-2.5-flash-lite`) | `0` | `65.536` | `768` *(ToT: 2048/1024)* | `1.800` tentativas, `20M` tokens, `US$ 1,00` |
| `gemma` *(próxima etapa)* | Ollama (`gemma3:4b`) | `0` | `16.384` | `768` *(ToT: 2048/1024)* | Sem cobrança (`0,0`) |

---

## 5. Abordagens e baselines implementados

- **`naive`** (`approaches/naive.py`): envia a sequência cronológica bruta + documentação de sensores + catálogo ao LLM.
- **`contextagent`** (`approaches/contextagent.py`): adaptação ICL (contextualização sensorial textual e seleção de ação), sem personas ou treino adicional.
- **`opencha`** (`approaches/opencha.py`): `Orchestrator`, `TreeOfThoughtPlanner`, `BaseTask` factuais (`GetSensorEvents`, `GetDeviceState`, `GetObjectHistory`, `GetActivityStatistics`, `GetActivityProcedure`) e `Response Generator`.
- **`openeda`** (`approaches/openeda.py`): fluxo nativo `EventBus` → `ProcessingTask` (`ADLState`) → `PlanningLayer` (`EndPlanning`, 1 consulta no encerramento) → `ActionLayer`.
- **`openeda_nosp`** (`approaches/openeda_nosp.py`): mesma estrutura arquitetural de camadas do `OpenEDA`, armazenando apenas as observações brutas na `ProcessingTask` sem atributos derivados.
- **`openeda_nocep`** (`approaches/openeda_nocep.py`): fluxo nativo com `cep_rule = None` (`CEPEngine.evaluate(..., None) -> True` em todo evento).
- **`openeda_cep`** (`approaches/openeda_cep.py`): fluxo nativo com `ADLEvidenceCEPRule` (`phone_start_end`, `cabinet_item_cycle`, `window_15_2modalities`, `episode_end`; buffer máximo da `ProcessingLayer` = `2048`).
- **Baselines convencionais** (`baselines.py`): `deterministic` (regras explícitas sobre sensores), `naive_bayes` (Naive Bayes discreto com suavização de Laplace) e `markov` (cadeia de Markov de 1ª ordem por atividade).

---

## 6. Ambiente e dependências

```zsh
cd experiments
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.lock.txt
```

Para execução com Gemini, configure `GEMINI_API_KEY` no arquivo `.env` na raiz do repositório ou no ambiente do terminal.

---

## 7. Comandos de validação, execução e avaliação offline

### Validação e testes unitários (sem chamadas reais)

```zsh
cd experiments
.venv/bin/python validate.py
# Ou apenas os testes:
.venv/bin/python -m pytest -q tests
```

### Simulação e cálculo offline (sem chamadas reais)

```zsh
# Baselines convencionais (LOPO em development e treino dev -> avaliação final)
.venv/bin/python run_baselines.py --set development --lopo-dev
.venv/bin/python run_baselines.py --set final

# Simulação offline do CEP vs. NoCEP (apenas contagem de invocações, janelas e contextos)
.venv/bin/python evaluate_cep.py --simulate --set development
.venv/bin/python evaluate_cep.py --simulate --set final
```

### Execução manual com LLM real (`run_experiments.py`)

```zsh
# 1. Conferir plano e tetos sem enviar requisições:
.venv/bin/python run_experiments.py --model gemini --approach all --set pilot --dry-run

# 2. Comparação das 4 arquiteturas:
.venv/bin/python run_experiments.py --model gemini --approach all --set pilot
.venv/bin/python run_experiments.py --model gemini --approach all --set final

# 3. Ablação OpenEDA-NoSP:
.venv/bin/python run_experiments.py --model gemini --approach openeda_nosp --set final

# 4. Avaliação do CEP:
.venv/bin/python run_experiments.py --model gemini --approach openeda_nocep openeda_cep --set development
.venv/bin/python run_experiments.py --model gemini --approach openeda_cep --set final
```

*(Para executar com Gemma 3 4B localmente via Ollama, substitua `--model gemini` por `--model gemma`.)*

### Avaliação offline de diretórios gerados

```zsh
.venv/bin/python evaluate_results.py results/<CAMINHO_DA_EXECUCAO>

# Comparação pareada da ablação (OpenEDA vs. OpenEDA-NoSP):
.venv/bin/python compare_ablation.py \
  --openeda results/architecture_comparison/gemini/final \
  --nosp results/specialized_processing_ablation/gemini/final

# Comparação CEP (CEP vs. NoCEP ou CEP vs. OpenEDA):
.venv/bin/python evaluate_cep.py --run results/cep_evaluation/gemini/development
.venv/bin/python evaluate_cep.py \
  --cep results/cep_evaluation/gemini/final_cep \
  --openeda results/architecture_comparison/gemini/final
```

---

## 8. Localização dos resultados

Todos os resultados organizados e seu índice completo (incluindo mapeamento dos identificadores originais, histórico preservado e trilha de backups descartados) estão em [`results/README.md`](results/README.md) e [`results/run_mapping.json`](results/run_mapping.json).

---

## 9. Limitações metodológicas conhecidas

1. **HAR episódico pré-segmentado:** fronteiras dos episódios e encerramento são informados externamente; não avalia segmentação automática nem reconhecimento contínuo sem limites.
2. **Condição experimental vs. erro real:** rótulos `adl_error`/`adl_noerror` indicam condição programada; parte das etapas não é observável pelos sensores e valores analógicos (`AD1-*`) não possuem calibração física ON/OFF.
3. **Baselines convencionais *post hoc*:** projetados após a obtenção dos resultados dos LLMs; embora tenham utilizado exclusivamente os 20 episódios de `development` e `knowledge.py` para definição/treino, não são contemporâneos ao desenho inicial.
4. **Avaliação do `OpenEDA-NoCEP` no conjunto `final`:** executada integralmente por reprodução offline (`10.712` oportunidades de inferência e `72,99 MB` de contextos), enquanto a comparação pareada com inferência real `OpenEDA-NoCEP` vs. `OpenEDA-CEP` foi realizada em `development` (`20` episódios, `1.133` consultas reais) devido ao teto de custo e tempo (~3h) para `10.712` chamadas sequenciais no `final`.
5. **Poder estatístico em `development` e `final`:** `development` contém apenas 4 participantes (`N = 20`); ausência de significância em bootstrap agrupado por participante não comprova equivalência estatística.
6. **Gemma 3 4B:** configurado em `settings.py` com janela de `16.384` tokens, porém ainda não executado até este checkpoint.
