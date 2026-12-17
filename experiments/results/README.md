# Índice Consolidado de Resultados (`experiments/results`)

Este diretório organiza todas as execuções válidas do projeto até o checkpoint pré-Gemma, separando claramente **inferências reais**, **reproduções/baselines offline** e **estimativas/arquivos históricos**.

---

## 1. Estrutura dos diretórios

```text
results/
├── architecture_comparison/
│   └── gemini/
│       ├── development/                  # Orig: 20261217T032231Z-8c70b3d0 (4 abordagens, 20 eps, REAL)
│       └── final/                        # Orig: 20261217T033114Z-0e13cd70 (4 abordagens, 200 eps, REAL)
├── conventional_baselines/
│   ├── development/                      # Orig: 20261217T135328Z-6f348c8f (LOPO dev, 20 eps, OFFLINE)
│   └── final/                            # Orig: 20261217T135329Z-cbbc78d4 (Treino dev -> final, 200 eps, OFFLINE)
├── specialized_processing_ablation/
│   └── gemini/
│       ├── development/                  # Orig: 20261217T142100Z-d334d3cc (OpenEDA-NoSP, 20 eps, REAL)
│       └── final/                        # Orig: 20261217T142702Z-83758411 (OpenEDA-NoSP, 200 eps, REAL)
├── cep_evaluation/
│   └── gemini/
│       ├── development/                  # Orig: 20261217T153039Z-dcefd257 (NoCEP vs CEP, 20 eps, REAL)
│       ├── final_cep/                    # Orig: 20261217T155858Z-f59509d6 (OpenEDA-CEP, 200 eps, REAL)
│       └── offline_simulation/           # Simulação offline NoCEP vs CEP (20 e 200 eps, SEM LLM REAL)
├── historical/                           # Experimentos exploratórios, substituídos e snapshots antigos
├── run_mapping.json                      # Mapeamento máquina-legível (ID original <-> caminho atual)
└── validation.json                       # Marcador de integridade para run_experiments.py
```

Todos os manifestos (`manifest.json`) das execuções preservam seus campos originais e registram `original_run_id` com o identificador original de execução.

---

## 2. Índice consolidado das execuções oficiais vigentes

| Linha experimental | Novo caminho | ID original | Natureza | Modelo | Conjunto (Episódios) | Consultas | Custo (USD) | Situação |
|---|---|---|---|---|---|---:|---:|---|
| Arquiteturas (`Naive`, `ContextAgent`, `openCHA`, `OpenEDA`) | [architecture_comparison/gemini/development](architecture_comparison/gemini/development/manifest.json) | `20261217T032231Z-8c70b3d0` | **Inferência real** | Gemini 2.5 Flash-Lite | `development` (`20`) | `120` | `\$0,0437` | Válido (`80/80` ok) |
| Arquiteturas (`Naive`, `ContextAgent`, `openCHA`, `OpenEDA`) | [architecture_comparison/gemini/final](architecture_comparison/gemini/final/manifest.json) | `20261217T033114Z-0e13cd70` | **Inferência real** | Gemini 2.5 Flash-Lite | `final` (`200`) | `1.200` | `\$0,4386` | Válido (`800` concl., `2` falhas: 1 `contextagent`, 1 `opencha`); referência p/ ablação e CEP |
| Baselines (`Deterministic`, `Naive Bayes`, `Markov`) | [conventional_baselines/development](conventional_baselines/development/manifest.json) | `20261217T135328Z-6f348c8f` | **Offline determinístico/estatístico** | Não-LLM | `development` (`20`, LOPO) | `0` | `\$0,00` | Válido (`60/60` ok) |
| Baselines (`Deterministic`, `Naive Bayes`, `Markov`) | [conventional_baselines/final](conventional_baselines/final/manifest.json) | `20261217T135329Z-cbbc78d4` | **Offline determinístico/estatístico** | Não-LLM | `final` (`200`) | `0` | `\$0,00` | Válido (`600/600` ok) |
| Ablação (`OpenEDA-NoSP`) | [specialized_processing_ablation/gemini/development](specialized_processing_ablation/gemini/development/manifest.json) | `20261217T142100Z-d334d3cc` | **Inferência real** | Gemini 2.5 Flash-Lite | `development` (`20`) | `20` | `\$0,0058` | Válido (`20/20` ok) |
| Ablação (`OpenEDA-NoSP`) | [specialized_processing_ablation/gemini/final](specialized_processing_ablation/gemini/final/manifest.json) | `20261217T142702Z-83758411` | **Inferência real** | Gemini 2.5 Flash-Lite | `final` (`200`) | `200` | `\$0,0575` | Válido (`200/200` ok) |
| CEP pareado (`OpenEDA-NoCEP` vs. `OpenEDA-CEP`) | [cep_evaluation/gemini/development](cep_evaluation/gemini/development/manifest.json) | `20261217T153039Z-dcefd257` | **Inferência real** | Gemini 2.5 Flash-Lite | `development` (`20`) | `1.133` | `\$0,2639` | Válido (`40/40` ok, `0` falhas) |
| CEP fluxo offline (`NoCEP` vs. `CEP`) — Dev | [cep_offline_development.json](cep_evaluation/gemini/offline_simulation/cep_offline_development.json) | `offline_sim` | **Reprodução offline + estimativa de tokens/custo** | Simulado (`_SimulatedPlanningLLM`) | `development` (`20`) | `0` reais | `\$0,00` | Válido (`1.086` vs `47` oportunidades) |
| CEP fluxo offline (`NoCEP` vs. `CEP`) — Final | [cep_offline_final.json](cep_evaluation/gemini/offline_simulation/cep_offline_final.json) | `offline_sim` | **Reprodução offline + estimativa de tokens/custo** | Simulado (`_SimulatedPlanningLLM`) | `final` (`200`) | `0` reais | `\$0,00` | Válido (`10.712` vs `488` oportunidades) |
| CEP fluxo real (`OpenEDA-CEP`) | [cep_evaluation/gemini/final_cep](cep_evaluation/gemini/final_cep/manifest.json) | `20261217T155858Z-f59509d6` | **Inferência real** | Gemini 2.5 Flash-Lite | `final` (`200`) | `488` | `\$0,1192` | Válido (`200/200` ok, `0` falhas de episódio) |

---

## 3. Resumo dos resultados consolidados (Conjunto `final` — 200 episódios)

### A. Comparação arquitetural, baselines convencionais e ablação (`Gemini 2.5 Flash-Lite` / `Offline`)

| Abordagem | Natureza | Acurácia (`200` eps.) | F1 macro | Tokens totais | Tempo inferência | Origem |
|---|---|---:|---:|---:|---:|---|
| **Determinístico** | Offline | **83,5%** | `0,8345` | `0` | `0 s` | `conventional_baselines/final` |
| **Markov Model** | Offline | **82,0%** | `0,7933` | `0` | `0 s` | `conventional_baselines/final` |
| **Naive Bayes (discreto)** | Offline | **76,5%** | `0,7600` | `0` | `0 s` | `conventional_baselines/final` |
| **Naive (LLM)** | Inferência real | **65,5%** (`131/200`) | `0,5833` | `538.370` | `195,02 s` | `architecture_comparison/gemini/final` |
| **OpenEDA (LLM)** | Inferência real | **63,5%** (`127/200`) | `0,5898` | `450.690` | `166,08 s` | `architecture_comparison/gemini/final` |
| **ContextAgent (LLM)** | Inferência real | **54,0%** (`108/200`, `199` vál.) | `0,4836` | `617.568` | `164,18 s` | `architecture_comparison/gemini/final` |
| **openCHA (LLM)** | Inferência real | **52,5%** (`105/200`, `199` vál.) | `0,4679` | `2.143.921` | `994,17 s` | `architecture_comparison/gemini/final` |
| **OpenEDA-NoSP (ablação)** | Inferência real | **46,5%** (`93/200`) | `0,3622` | `544.508` | `179,84 s` | `specialized_processing_ablation/gemini/final` |

*(No desenvolvimento `development`, `20` episódios: `OpenEDA` = `70,0%` / `0,6609` vs. `OpenEDA-NoSP` = `45,0%` / `0,3275`; `Naive` = `65,0%`, `ContextAgent` = `55,0%`, `openCHA` = `50,0%`; LOPO baselines: `Determinístico` `95,0%`, `Markov` `85,0%`, `Naive Bayes` `80,0%`.)*

### B. Avaliação do CEP (`OpenEDA-NoCEP` vs. `OpenEDA-CEP`)

- **Inferência real pareada em `development` (`20` episódios, [cep_vs_nocep_dev.json](cep_evaluation/gemini/development/cep_vs_nocep_dev.json)):**
  - `OpenEDA-NoCEP` vs. `OpenEDA-CEP`: acurácia final **`70,0%` vs. `70,0%`** (`20/20` decisões finais idênticas, `F1 = 0,6609`), consultas **`1.086 → 47` (`-95,67%`; `-97,47%` em eventos sensoriais)**, tokens **`2.358.668 → 105.708` (`-95,52%`)**, custo **`\$0,2526 → \$0,0114` (`-95,50%`)**, tempo de inferência **`1.060,43 s → 41,77 s` (`-96,06%`)**, acurácia na 1ª consulta **`30,0% → 65,0%`**, estabilidade `1ª == final` **`30,0% → 85,71%`**.
- **Conjunto `final` (`200` episódios):**
  - Reprodução offline ([cep_offline_final.json](cep_evaluation/gemini/offline_simulation/cep_offline_final.json)): `10.712` oportunidades em fluxo evento-a-evento (`10.512` sensoriais + `200` `end`) reduzidas para `488` disparos (`-95,44%` total; `-97,26%` sensoriais) e `-95,31%` no volume de contextos (`72.992.267 B → 3.424.918 B`). *(Nota: no conjunto `final`, `OpenEDA-NoCEP` não teve inferência real executada devido ao custo/tempo de `10.712` chamadas; os tokens/custos listados no bloco `real_inference_estimate_gemini` desse arquivo são estimativas pré-execução.)*
  - Execução real do `OpenEDA-CEP` ([cep_final_summary.json](cep_evaluation/gemini/final_cep/cep_final_summary.json)): `488` consultas reais (`200/200` concluídos, `0` falhas de episódio, `1` resposta inválida intermediária recuperada em `p16.t3`), **`63,5%` de acurácia final** (`F1 = 0,5898`), **`41,0%` (`82/200`)** com reconhecimento antecipado estável correto (antecipação média `224,98 s`) e **`59,0%` (`118/200`)** sem reconhecimento antecipado (`45` no encerramento + `73` erros), com **`86,71%`** de estabilidade `1ª == final` (`143` multi-etapa) ao custo de `1.115.478` tokens (`\$0,1192`).

---

## 4. Área histórica (`results/historical/`)

Preservada para rastreabilidade metodológica:

| Caminho | ID original | Finalidade / Motivo da substituição |
|---|---|---|
| `historical/har_v2_proactive_score_pilot_gemini` | `20261217T025053Z-9c9fe9fb` | Piloto `har-actions-v2` (Proactive Score) que motivou a adoção do contrato `har-actions-direct-v3`. |
| `historical/diagnostic_har_v3_before_timeline_fix_gemini` | `20261217T031209Z-9a3b5bb9` | Diagnóstico de 5 episódios pré-enriquecimento da `ADLState` (`openeda` 40%). |
| `historical/diagnostic_har_v3_after_timeline_fix_gemini` | `20261217T032001Z-5ffaf78a` | Diagnóstico de 5 episódios pós-ajuste da `ADLState` (`openeda` 80%). |
| `historical/cep_periodic_pilot_gemini` | `20261217T145159Z-320fe81b` | Piloto real `openeda_periodic` vs. `openeda_cep` em `development`; preservado após descartar `Periodic` em favor de `NoCEP vs. CEP`. |
| `historical/cep_final_superseded_run` | `20261217T150343Z-4a1277a7` | Execução final anterior do `OpenEDA-CEP` (`483` consultas, `1` falha por interrupção em `p16.t3`), substituída por `cep_evaluation/gemini/final_cep`. |
| `historical/desvios_preservados` | — | Código, snapshot e resultados de referência anteriores à migração para HAR. |
| `historical/har_classification_preservado` | — | Snapshot da implementação `har-episodic-v1`. |
| `historical/viabilidade_tarefas` | — | Estudo offline inicial e correção de mapeamento dos sensores `AD1-*`. |
| `historical/archived_checks` | — | Logs antigos de validação e arquivos `prompt_examples*.json`. |

---

## 5. Execuções excluídas com cópia de segurança externa

Antes da remoção permanente de `results/`, os 13 itens sem utilidade experimental (10 rodadas automáticas `--mock` do `validate.py`, 1 piloto inicial corrigido `20261217T144826Z-91fe5e27`, 1 execução interrompida por `KeyboardInterrupt` no 1º episódio `20261217T152706Z-98180b70` e `pytest.xml`) foram copiados integralmente para:

`/Users/alex.paiva/Documents/OpenEDA_backup_resultados_descartados_20261217`

A lista detalhada e o motivo de cada exclusão estão registrados em [run_mapping.json](run_mapping.json) e em `BACKUP_MANIFEST.json` na pasta de backup.
