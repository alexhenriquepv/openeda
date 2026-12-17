# CASAS ADL: viabilidade de desvios observáveis e reconhecimento de atividades

## Decisão sugerida

HAR episódico é a alternativa mais viável para a comparação principal neste momento: existe referência de atividade anterior e independente dos atributos calculados, e uma avaliação offline por participante encontrou informação discriminativa. Isso não demonstra superioridade do OpenEDA. A detecção dos erros programados deve permanecer uma análise exploratória de observabilidade: nos dez episódios do piloto, as observações não bastam para comprovar ou excluir esses erros específicos sem hipóteses adicionais.

Não houve consulta aos modelos. Não foram criados módulos ou novas implementações. A única edição de código foi a centralização do mapeamento analógico solicitada em `knowledge.py`. Os testes de mesa e classificadores desta análise foram executados por comandos temporários, sem instalar bibliotecas novas ou modificar os pipelines.

## 1. Mapeamento analógico e preservação do histórico

| Sensor | Mapeamento adotado |
|---|---|
| AD1-A | stove burner |
| AD1-B | hot water |
| AD1-C | cold water |

A referência é Chen e Cook (2011), *Energy Outlier Detection in Smart Environments*, Figura 2, terceira página do PDF: [artigo](https://eecs.wsu.edu/~cook/pubs/aaai11w1.pdf). A figura foi inspecionada visualmente; suas legendas identificam AD1-A como burner, AD1-B como hot e AD1-C como cold. Esse mapeamento também corresponde à figura original do gabinete fornecida no dataset.

O texto do [Zenodo](https://zenodo.org/records/15712834) descreve A/B como água e C como fogão, em desacordo com as figuras. A escolha pelas figuras está documentada em `ANALOG_MAPPING_SOURCE`, e `ANALOG_MAPPING` constitui o ponto único dos nomes. O conhecimento público comum deriva desse mapeamento; não apresenta identidades alternativas nos novos prompts. A presença de AD1-A nos 44 episódios de preparação de alimentos foi conferida como corroboração estrutural, sem treinamento ou avaliação de classificadores no conjunto final. Não é uma regra exclusiva: no desenvolvimento, há também uma ocorrência de AD1-A em episódio de alimentação.

Identificar o dispositivo não calibra o sensor. Nenhum limiar foi estabelecido; nenhum número analógico foi convertido em ligado/desligado; os dados originais e preparados não foram alterados.

Os prompts e resultados do primeiro piloto permanecem históricos, com a documentação que efetivamente receberam. Não foram reescritos para aparentar uso retroativo do mapeamento novo. A cópia anterior de `knowledge.py` e os hashes da alteração estão em `results/viabilidade_tarefas`. Os fontes originais das arquiteturas continuam correspondendo aos hashes da validação anterior. O marcador de validação foi preservado e fica desatualizado pela alteração de conhecimento: não autoriza novas inferências até uma futura revisão e validação do protocolo. O teste existente que exige o antigo texto de conflito também precisará ser atualizado na etapa de implementação; não foi modificado nesta análise.

## 2. Desvios observáveis: evidência dos dez episódios

Atributos foram calculados exclusivamente dos eventos, pela classe `ADLState` existente, antes de consultar a condição para apresentar a tabela. A condição identifica qual erro foi programado, não determina os atributos nem prova que ele aconteceu. Tempos abaixo são segundos relativos à primeira observação legítima do episódio; não são horários absolutos.

| Atividade e registros do piloto | Evidência efetivamente disponível | O que se pode concluir sobre o erro programado |
|---|---|---|
| Ligação: p04.t1 e p17.t1 | Ambos têm exatamente um START e um END de asterisk. Os intervalos são 47 s e 31 s. Em p04, I08 registra ABSENT em 11,977460 e PRESENT em 119,953858; p17 não registra I08. | Uso do telefone é observado, mas o número discado não aparece. Não há evidência de rediscagem nesses dois pares. Duração diferente ou ausência de I08 não prova número errado. Erro específico indeterminado nos dois episódios. |
| Lavar mãos: p43.t2 e p27.t2 | AD1-B tem 5 e 7 leituras. Últimas leituras: 0,092228 em 26,277140 e 0,283676 em 43,970777. As médias são 0,29744990 e 0,24119239. | A trajetória numérica é observável. Não há leitura digital de fechamento nem calibração de nível para fluxo. A média do episódio sem erro programado é inclusive maior. Não é válido fabricar um limiar usando esse contraste. Permanência da água ligada é indeterminada nos dois. |
| Preparar alimentos: p04.t3 e p27.t3 | AD1-A tem 17 e 51 leituras. Faixas 2,81801–3,31294 e 2,81387–3,32661, bastante sobrepostas. Últimas leituras: 2,88004 e 2,99942; suas médias são 3,04521529 e 3,02906314. | O dispositivo monitorado é o fogão. Quantidade maior de leituras não é quantidade maior de ativações. Sem relação calibrada com estado físico e sem confirmação de desligamento, não se comprova que ficou ligado. Erro específico indeterminado nos dois. |
| Alimentação: p43.t4 e p27.t4 | p43 tem uma mensagem I06=ABSENT em 3,112028. p27 não tem mensagem I06. | A primeira observação indica recipiente fora do suporte do sensor; não comprova transporte à sala nem ingestão. A falta de leitura no outro episódio não prova omissão. O erro de não levar o recipiente não é comprovável só com esses registros. |
| Limpeza: p43.t5 e p27.t5 | p43 tem 17 leituras de água quente e 2 de água fria. p27 não tem AD1-B/AD1-C. Há movimento em ambos. | Há leituras de sensores de água no primeiro caso. Ausência de leitura no segundo, sem garantia de cobertura, não demonstra ausência de uso. Também não há observação direta de detergente. Não se pode concluir automaticamente que houve limpeza sem água. |

As propriedades observadas da tabela são classificáveis, como “há um par START/END” ou “I06 foi observado ABSENT”. Porém, transformar essas propriedades nas próprias referências de avaliação seria uma tarefa mecânica definida pelos atributos, não validação independente da detecção dos erros do dataset. Não propomos essa substituição.

Para os cinco erros específicos, a conclusão no piloto é insuficiência de evidência, não uma nova verdade de referência “normal”. Isso não demonstra que todos os 220 episódios sejam inúteis, nem impede um classificador estatístico de prever a condição atribuída; apenas distingue previsão de condição/coorte de identificação verificável de um desvio físico.

### 2.1 Estados e atributos confiáveis

| Grandeza | Cálculo legítimo | Limite interpretativo |
|---|---|---|
| Contagem | Número de mensagens por sensor e valor, incluindo duplicidades sinalizadas | Não é número de usos, ciclos ou intervalos físicos. |
| Último estado observado | Valor da mensagem mais recente e seu timestamp | Não garante o estado físico no encerramento. |
| Transição observada discreta | Mudança entre dois valores consecutivos diferentes do mesmo sensor | A primeira leitura não constitui uma transição; k estados distintos consecutivos dão k−1 mudanças observadas. |
| Intervalo entre observações | Diferença dos timestamps escolhidos, explicitando quais leituras delimitam o cálculo | Não é automaticamente duração ON, de ocupação ou de uso do objeto. |
| Intervalo START/END | Diferença entre início e fim registrados do telefone, com pareamento válido | Não informa o número chamado, conteúdo ou sucesso do procedimento. |
| Duração observada do episódio | Último timestamp retido menos o primeiro | Não inclui trechos sem observação fora desse recorte e não mede necessariamente toda a duração física da atividade. |
| Analógicos | Contagem, primeiro/último valor, mínimo, máximo, média e desvio-padrão das leituras | Média amostral não é média ponderada pelo tempo. Não representa automaticamente fluxo, energia, potência ou estado ON/OFF. |
| Histórico de objetos | Sequência temporal de PRESENT/ABSENT e mudanças observadas | ABSENT significa fora do suporte, não desaparecimento do objeto nem prova de uso. |

A ProcessingTask existente entrega essas contagens, timestamps, estados finais observados, transições de objetos/gabinete/telefone, intervalos entre transições e estatísticas analógicas. Não entrega duração física calibrada de ativação. Ela agrega movimento sem reter a sequência ON/OFF completa no snapshot; durações desses estados não podem ser reconstruídas apenas de contagens e primeiro/último timestamp. Para intervalos digitais emparelhados seria preciso usar os eventos, verificar alternância e marcar censura inicial/final, além de explicitar a hipótese de persistência do estado entre mensagens. Nenhuma mudança de implementação foi feita aqui.

### 2.2 Testes de mesa de observabilidade

**Telefone p04.t1:** START em 67,399459 → END em 114,399459 → diferença de 47,000000 s. Há duas mensagens e uma mudança START→END, não duas ligações. O número discado continua desconhecido. I08 passa de ABSENT para PRESENT com diferença de 107,976398 s; isso não prova indisponibilidade do livro durante a ligação — ele pode estar fora do suporte justamente porque foi retirado para consulta.

**Água quente p43.t2:** valores 0,0355865 → 0,356998 → 0,466843 → 0,535594 → 0,092228, em tempos crescentes. São cinco amostras, não cinco ativações. O intervalo entre primeira e última amostra é 18,304300 s; a redução na última leitura é observável, mas nenhum desses cálculos estabelece “água desligada”.

**Medicamento p43.t4:** única leitura I06=ABSENT em 3,112028 → contagem 1, zero mudanças observadas e ausência de um par temporal completo no episódio. O intervalo físico de retirada não pode ser calculado. Uma observação PRESENT posterior na atividade de limpeza não pode ser usada para decidir retrospectivamente este episódio: seria informação futura em outra oportunidade de decisão.

## 3. Viabilidade de HAR episódico

A tarefa seria identificar uma de cinco atividades em um episódio já segmentado, sem conhecer a atividade corrente. A fronteira do episódio continuaria informada; não seria reconhecimento contínuo nem detecção de fronteiras.

Há indícios sensoriais compreensíveis: observações do telefone, leituras de água, fogão, manipulação dos objetos e padrões de movimento/tempo. Eles não são exclusivos ou infalíveis. I06 pode aparecer na limpeza quando o recipiente é devolvido; preparo, alimentação e limpeza compartilham utensílios; uma condição de erro pode remover justamente um sinal característico da atividade.

Os atributos atuais são candidatos a HAR sem aprender o rótulo: contagens de mensagens/valores, estados finais observados, transições de objetos, estatísticas analógicas, duração observada e intervalos. Presença de leituras pode ser um sinal estatístico, mesmo quando sua ausência não prova omissão de um passo. São usos epistemicamente diferentes do mesmo atributo.

### 3.1 Avaliação offline por participante

Foram usados somente os 20 episódios dos quatro participantes já reservados para desenvolvimento: p04, p17, p27 e p43, com cinco atividades por pessoa. O teste Leave-One-Participant-Out tem quatro rodadas: 15 episódios de três pessoas para treinar e cinco da quarta para avaliar. Não há participante compartilhado entre treino e validação de uma rodada. Os 200 episódios finais não foram usados para treinar, escolher parâmetros ou calcular métricas HAR. A conferência estrutural de AD1-A nos 44 episódios de preparo foi feita separadamente, como solicitado; não se deve descrever o conjunto como totalmente desconhecido quanto à sua estrutura.

Os algoritmos foram centroide mais próximo por distância euclidiana e Gaussian Naive Bayes, implementados apenas em comandos temporários com NumPy. Não houve busca de hiperparâmetros, seleção de melhores sensores ou ajuste por rótulos. Padronização foi calculada só no treino de cada rodada. O Naive Bayes usou variância por classe com regularização fixa de 10⁻⁶ após padronização. O vocabulário de 40 sensores veio do catálogo público, não de seleção por atividade.

| Representação | Centroide: acurácia | Centroide: F1 macro | Gaussian NB: acurácia | Gaussian NB: F1 macro |
|---|---:|---:|---:|---:|
| 40 contagens por sensor | 90% (18/20) | 0,903 | 80% (16/20) | 0,805 |
| Vetor numérico dos atributos atuais | 85% (17/20) | 0,843 | 80% (16/20) | 0,796 |
| Somente duração, controle | 65% (13/20) | 0,604 | 60% (12/20) | 0,542 |
| Classe majoritária do treino | 20% | — | 20% | — |

O vetor de atributos tem 1.085 dimensões: cinco atributos globais e 27 por sensor (presença de observação, contagem, primeiro/último tempo, contagens de oito valores discretos, codificação do último valor discreto, quatro estatísticas numéricas, primeiro/último número e contagem de mudanças discretas retidas). Valores ausentes foram representados por zero junto de um indicador de presença; isso não os interpreta como dispositivos desligados. Não foram incluídos atividade, condição, participante, ID do episódio, nome de arquivo, ordem da tarefa, horário absoluto, procedimento correto ou justificativa de referência. O alto número de dimensões para tão poucos exemplos é uma limitação, não uma recomendação para o protocolo final.

No centroide por contagens, três participantes tiveram 5/5 acertos; p27 teve 3/5. Os dois erros foram alimentação e limpeza confundidas com lavar mãos. Com os atributos, os resultados por participante foram 4/5, 5/5, 3/5 e 5/5. São quatro grupos e uma amostra pequena; não há base para estimar uma precisão estável em pessoas novas nem para tratar episódios correlacionados da mesma pessoa como independentes em um intervalo de confiança simples.

O controle de duração mostra que o protocolo roteirizado deixa pistas de comprimento temporal. O resultado de contagens é maior, mas não elimina essa limitação de validade externa. Esses números são de classificadores convencionais e não são desempenho Naive versus OpenEDA com LLM. Também não mostram vantagem dos atributos especializados: contagens simples foram melhores no centroide e empataram em acurácia no Naive Bayes.

**Teste de mesa HAR:** em p04.t3, os eventos fornecem 90 mensagens, 17 delas AD1-A, além de observações de objetos e água. O processamento produz esses números sem receber a classe. Retirados todos os metadados de atividade, o centroide treinado nos outros três participantes prevê a classe de preparo; só então a previsão é comparada à referência t3. Em p27.t4, a ausência de I06 e os padrões de movimento/água levam o centroide por contagens a prever lavar mãos; a referência é alimentação. Esse erro real demonstra que associação estatística não é identificação garantida e que a condição de erro pode dificultar HAR.

### 3.2 Vazamentos a remover e controle da ordem

Para uma futura implementação HAR, retirar da entrada pública a atividade corrente e qualquer campo ou procedimento selecionado a partir dela. O método `knowledge(activity)` hoje revela diretamente nome e procedimento corretos. No OpenEDA, isso reaparece em `features.documentation`; no openCHA, tanto a consulta quanto GetActivityProcedure usam a atividade verdadeira. Esses caminhos não podem permanecer.

Também não enviar `t1`–`t5`, nomes/pastas originais, IDs que codifiquem tarefa, condição, participante, timestamps absolutos ou índice da posição na sequência experimental. Os campos podem continuar no arquivo privado do avaliador. A taxonomia comum pode apresentar as cinco candidatas e seus significados igualmente; o vazamento é escolher a candidata correta antes da inferência, não apresentar o conjunto de classes.

É necessário embaralhar a ordem de apresentação por uma seed fixada independentemente das classes e das condições, usar a mesma ordem nas quatro abordagens, reiniciar o estado a cada episódio e não fornecer histórico de atividades anteriores, próximas ou sua posição no protocolo. Tempos relativos e ordem interna das observações devem ser preservados. Uma sequência de classificação por participante na ordem t1→t5 não é uma avaliação HAR cega se essa ordem estiver disponível ao agente. A divisão por participantes continua obrigatória; uma divisão aleatória por eventos ou episódios da mesma pessoa seria inadequada.

### 3.3 Adaptação futura de prompts, preservando os fluxos arquiteturais

Estas são propostas, não alterações implementadas nesta etapa.

| Abordagem | Adaptação de tarefa/entrada, sem trocar a arquitetura |
|---|---|
| Naive | Documentação comum, cinco candidatas e sequência completa; pedir a classe sustentada pelas observações, sem informar a atividade corrente. |
| ContextAgent ICL | Manter uma frase por observação e raciocínio contextual, mas retirar a atividade correta do contexto. A saída passa a ser reconhecimento de atividade; Proactive Score não é confiança HAR e não deve determinar a classe por um limiar. Isso é uma adaptação ICL para HAR, não reprodução da tarefa proativa original. |
| openCHA | ToT e Response Generator continuam nativos. Tasks consultam eventos, históricos, estados observados e estatísticas reais. GetActivityProcedure deve disponibilizar o catálogo comum ou um procedimento solicitado explicitamente pelo planejador, nunca retornar secretamente o correto usando o rótulo. |
| OpenEDA | Manter ingestão individual, estado por episódio e decisão no encerramento. ProcessingTask produz atributos sem receber a atividade verdadeira. A camada de planejamento recebe o catálogo completo e a documentação comum; a ação local registra a classe final. |

O contrato final deverá ser comum e multiclasses, com evidências e possibilidade explícita de indeterminação quando justificável. Não reaproveitar a classificação normal/desvio nem apresentar um score proativo como probabilidade de atividade. As mesmas observações de origem, documentos, fronteiras e oportunidades de decisão precisam ser mantidos; custos de processamento e de todas as chamadas intermediárias devem ser contabilizados.

## 4. Comparação e decisão

| Critério | Desvios programados observáveis | HAR episódico |
|---|---|---|
| Referência disponível | Condição atribuída, sem comprovação da ocorrência física | Identidade da atividade roteirizada, registrada antes da extração de atributos |
| Observabilidade no piloto | Insuficiente para os cinco erros específicos sem hipóteses extras | Há sinal discriminativo; avaliação por participante alcançou 80–90% em representações multissensoriais |
| Limites ainda presentes | Calibração, cobertura, estados iniciais/finais e correspondência condição/erro | Amostra pequena, protocolo roteirizado, pistas de duração e fronteiras previamente dadas |
| Risco de circularidade | Alto se o alvo for redefinido como a presença do atributo que o detecta | Controlável usando o rótulo original só no avaliador e retirando-o da entrada |
| O que poderia avaliar sobre OpenEDA | Ainda não há base robusta para qualidade de detecção de erro físico | Se atributos preservam informação de classe com custo menor, mantendo qualidade e cobertura comparáveis |
| Vantagem demonstrada do OpenEDA | Nenhuma | Nenhuma; os controles simples não favoreceram o vetor especializado |

Recomendação: avançar na definição de HAR episódico como tarefa principal, sem implementar ou executar novos experimentos ainda. Congelar o controle de vazamento, o contrato multiclasses, a separação por participantes e as métricas antes do teste final. A referência é independente dos atributos, mas continua sendo atividade roteirizada; não autoriza afirmar reconhecimento naturalístico ou segmentação automática. O conjunto final deve permanecer sem uso para ajuste de prompts, limiares e parâmetros.

A detecção de desvios pode continuar como análise secundária de observabilidade ou depender de referência adicional de erros efetivamente observados. Não devemos forçar rótulos binários para vencer a insuficiência de evidência.

## 5. Artefatos da análise

- `VIABILIDADE_HAR_OFFLINE.json`: acurácia, F1 macro, matrizes, resultados por participante e previsões individuais de todas as seis combinações examinadas, incluindo os controles de duração.
- `results/viabilidade_tarefas/EVIDENCIAS_PILOTO.json`: atributos extraídos dos dez episódios, sem usar condição para construí-los.
- `results/viabilidade_tarefas/alteracao_mapeamento.json`: escopo e hashes da única edição de código.
- `dataset/aaai11w1.pdf`: cópia da referência fornecida; Figura 2 conferida.

Não houve novas consultas a Gemini, Ollama ou outros modelos. Nenhum resultado anterior foi sobrescrito e nenhuma nova arquitetura, módulo, classificador persistente ou protocolo HAR foi implementado.
