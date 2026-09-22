# 5. Avaliação e Validação

Este capítulo apresenta os resultados experimentais obtidos através de simulações controladas no diretório `laboratory`. O objetivo é quantificar os benefícios da arquitetura OpenEDA em comparação com uma abordagem "Naive" (puramente baseada em LLM).

## 5.1 Metodologia de Avaliação

### Ambiente de Testes
- **Sistema Operacional**: Windows 10/11 (Ambiente de Desenvolvimento)
- **Runtime**: Python 3.11+
- **Hardware**: Execução local em máquina padrão de desenvolvimento.

### Modelos Utilizados
- **Camada de Planejamento (PlanningLayer)**: Google Gemini 2.5 Flash (`gemini-2.5-flash`). Escolhido por ser um modelo eficiente e de baixo custo, ideal para aplicações IoT de alta frequência.
- **Camada de Processamento (ProcessingLayer)**:
    - *Motion Scenario*: Lógica determinística de threshold (Intensidade > 50) e classificação de tipo de objeto via metadados simulados.
    - *PPG Auth Scenario*: Verificação de qualidade de sinal (SNR > 20) como pré-requisito para autenticação.

### Dataset e Carga
Foram utilizados dados sintéticos gerados aleatoriamente para garantir reprodutibilidade e controle sobre a distribuição dos eventos.
- **Carga**: 100 eventos por cenário.
- **Distribuição**:
    - *Cenário 1 (Motion)*: 80% Ruído (Gatos/Sombras), 20% Relevante (Humanos).
    - *Cenário 2 (PPG)*: 70% Ruído/Inválido (Baixo SNR), 30% Válido (Alto SNR).

### Métricas Definidas
Para cada cenário, coletamos:
1.  **Latência E2E (End-to-End)**: Tempo total de processamento do evento até a decisão final.
2.  **Custo (Tokens)**: Soma de tokens de entrada e saída consumidos pela LLM.
3.  **Chamadas à LLM**: Quantidade de vezes que a camada cognitiva foi acionada.
4.  **Taxa de Sucesso**: Validação se a ação correta foi tomada para eventos relevantes.

---
*(Os resultados dos estudos de caso 1 e 2 são apresentados nos arquivos subsequentes `report_motion.md` e `report_ppg.md`)*
