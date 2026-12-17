# Análise do piloto HAR com ações locais

Execução `20261217T025053Z-9c9fe9fb`, tarefa `har-actions-v2`, Gemini 2.5 Flash-Lite. Vinte episódios de desenvolvimento por abordagem, quatro por atividade, dez de cada condição experimental. Nenhuma nova inferência ou alteração de código foi realizada nesta análise.

## Resultado principal

O mecanismo de solicitação e execução local funcionou para as ações válidas solicitadas pela Naive. Entretanto, o piloto não demonstrou reconhecimento satisfatório das cinco classes e não mostrou vantagem conjunta de qualidade e eficiência do OpenEDA. A Naive resolveu corretamente cinco dos vinte episódios; OpenEDA se absteve em todos.

| Indicador | Naive | OpenEDA |
|---|---:|---:|
| Episódios registrados | 20 | 20 |
| Consultas e tentativas | 20 / 20 | 20 / 20 |
| Respostas de decisão válidas | 12/20 | 20/20 |
| Seleções válidas de ação | 6/20 | 0/20 |
| Ausência de ação válida | 6/20 | 20/20 |
| Respostas inválidas | 8/20 | 0/20 |
| Seleções corretas | 5 | 0 |
| Acurácia entre seleções válidas | 83,33% (5/6) | Não definida |
| Acertos / todos os episódios | 25% (5/20) | 0% (0/20) |
| Cobertura de seleção | 30% | 0% |
| F1 macro condicional | 0,360 | Não definido |
| Argumentos válidos entre solicitações | 6/6 | Não aplicável |
| Sucesso técnico entre tentativas de ação | 6/6 | Não aplicável |

Seleção correta e acurácia HAR representam a mesma decisão. Não foram contadas como qualidades independentes. Ausência de ação OpenEDA não é classificação errada em uma matriz binária nem falha de execução; é abstinência, explicitada na cobertura e no indicador de acertos sobre todos os episódios. A taxa de execução de OpenEDA não é 100%: não houve tentativas para calculá-la.

## Reconhecimento por atividade

| Atividade, quatro episódios cada | Naive: corretas | Naive: erradas | Naive: sem ação | Naive: inválidas | OpenEDA: sem ação |
|---|---:|---:|---:|---:|---:|
| Making a phone call | 3 | 0 | 0 | 1 | 4 |
| Washing hands | 0 | 0 | 4 | 0 | 4 |
| Preparing food | 2 | 0 | 0 | 2 | 4 |
| Eating and medication | 0 | 0 | 1 | 3 | 4 |
| Cleaning utensils | 0 | 1 | 1 | 2 | 4 |

A Naive acertou 2/10 episódios da condição com erro programado e 3/10 da condição sem erro programado. OpenEDA não selecionou ações em nenhuma condição. A condição é somente um subgrupo privado, não a classe HAR a prever.

## Consumo e tempo

| Indicador | Naive | OpenEDA |
|---|---:|---:|
| Tokens de entrada | 54.656 | 49.498 |
| Tokens de saída | 9.373 | 3.915 |
| Tokens totais | 64.029 | 53.413 |
| Inferência | 42,01 s | 22,69 s |
| Processamento especializado medido | 0 s | 0,0050 s |
| Soma do tempo dos episódios | 42,04 s | 22,82 s |
| Custo estimado pelos preços configurados | US$ 0,0092148 | US$ 0,0065158 |

OpenEDA utilizou 9,44% menos tokens de entrada, 58,23% menos saída e 16,58% menos tokens totais. O custo estimado foi 29,29% menor e o tempo observado de inferência 46,00% menor. Não são ganhos de eficiência a qualidade equivalente: OpenEDA não realizou nenhuma seleção, enquanto Naive teve seis seleções e sete respostas truncadas. A saída mais curta e o comportamento de abstinência participam da diferença. Uma rodada sequencial também não estabelece uma vantagem estável de latência.

A execução total durou aproximadamente 65 segundos e registrou custo estimado/reservado de US$ 0,0157306. Os valores são estimativas pelos preços configurados, não confirmação de cobrança.

## Diagnóstico das falhas e dos comportamentos

**Naive: sete truncamentos.** As respostas atingiram o limite de geração e foram rejeitadas sem execução de ação. O modelo frequentemente enumera leituras e eventos extensamente em `evidence`, em vez de selecionar poucas evidências discriminativas. Isso expõe um limite da especificação atual: pede evidência factual, mas não limita a quantidade ou extensão da justificativa. Não é justificativa para aceitar JSON truncado ou completar a decisão por código.

**Naive: uma incompatibilidade score/ação.** Em p43.t4, o modelo retornou score 1 junto com RegisterHandWashing. Pela política previamente definida, score abaixo de 3 exige ausência de ação. A resposta foi rejeitada e não houve registro. Não seria correto mudar o score automaticamente para viabilizar a ferramenta; além disso, a referência é alimentação, não lavagem das mãos.

**OpenEDA: score 1 em todos os vinte episódios.** Todas as respostas são estruturalmente válidas, mas a cobertura é zero. Não é possível concluir que os atributos apagaram toda a informação ou que as cinco ações ficaram indisponíveis. Conferi o catálogo completo nos prompts e, no exemplo p04.t1, os atributos mantêm as duas observações START/END do telefone, seus timestamps, uma mudança observada e o intervalo de 47 segundos. Mesmo assim, a resposta foi score 1 e action null. É um problema comportamental da configuração modelo, representação e política; a causa específica não está isolada nesta rodada.

**Justificativas também exigem auditoria.** Em p43.t5, Naive selecionou RegisterCooking quando a referência é limpeza. A justificativa inventa valores AD1-B superiores a 1,5, embora os valores efetivos desse sensor no episódio estejam entre 0,0344537 e 0,55911. Em p04.t3, a seleção de preparo corresponde à referência, mas a justificativa chama leituras analógicas de AD1-A/AD1-B de estados ON, contrariando o conhecimento fornecido. Portanto, acerto de seleção não comprova fidelidade das evidências.

Os controles convencionais do relatório de viabilidade mostraram sinal discriminativo no desenvolvimento, mas não são comparação direta desta política de ações com LLM. Não demonstram que o LLM necessariamente reconhecerá a representação nem autorizam ajustar regras por episódio para obter as mesmas previsões.

## Execução local verificada

`activity_registry.jsonl` contém exatamente seis registros. Eles correspondem às seis ações válidas da Naive. `actions.jsonl` e os registros de episódio mostram argumentos vazios válidos e execução técnica bem-sucedida nas seis. Cinco registram a atividade correspondente à referência e um registra preparo em lugar de limpeza. Logo, a separação entre seleção, argumentos e sucesso técnico está funcionando: uma ação errada também pode executar corretamente.

Nenhum registro foi criado para OpenEDA, coerentemente com suas vinte decisões sem ação. Não houve falhas de escrita, bloqueios por argumentos inválidos ou retries de transporte nesta rodada. A execução técnica real dos cinco tipos de ação em todas as arquiteturas foi verificada nos testes automatizados anteriores; este piloto real exercitou apenas RegisterPhoneCall e RegisterCooking.

## Encaminhamento recomendado

Não avançar ainda para os 200 episódios finais. Preservar este resultado desfavorável como desenvolvimento.

Antes de outra inferência, revisar a especificação de saída para exigir poucas evidências curtas e discriminativas, com a mesma regra para todas as abordagens. Isso visa evitar cópia de eventos e truncamentos sem reparar decisões ou fornecer exemplos rotulados do teste. Verificar offline os prompts e exemplos de contrato, sobretudo o vínculo entre seleção de ferramenta e score, e a legibilidade dos atributos OpenEDA. Não reduzir o limiar somente para fazer OpenEDA agir.

A abstinência uniforme merece uma revisão controlada da tarefa e da representação; não permite atribuir desde já toda a responsabilidade à arquitetura ou resolver o problema por um classificador determinístico oculto. Qualquer alteração de política ou prompt deverá gerar nova versão e uma comparação comum das abordagens, mantendo as referências finais reservadas. A recomendação nesta análise não foi implementada: código, prompts, limites e respostas permanecem intactos.

## Rastreabilidade

Métricas: `results/20261217T025053Z-9c9fe9fb/evaluation-20261217T025247582813Z/metrics.json`. A análise também conferiu `manifest.json`, `episodes.jsonl`, `calls.jsonl`, `totals.json`, `private_references.json`, `actions.jsonl` e `activity_registry.jsonl`.
