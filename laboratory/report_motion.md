
## Resultados: MotionDetection

| Métrica | Abordagem "Naive" (Só LLM) | OpenEDA (Híbrido) | Ganho |
| :--- | :--- | :--- | :--- |
| **Events Processed** | 200 | 200 | - |
| **Chamadas à LLM** | 200 | 31 | 84.5% reduction |
| **Custo (Tokens)** | 36605 | 10019 | Economia de 72.6% |
| **Latência Média** | 1.1052s | 0.2524s | 4.4x mais rápido |
| **Ações Executadas** | 35 | 31 | - |
| **Erros** | 0 | 0 | - |

### Discussão
O cenário **MotionDetection** demonstrou a eficiência da abordagem em camadas. A filtragem determinística reduziu drasticamente o número de chamadas à LLM, resultando em menor latência e custo, mantendo a capacidade de agir sobre os eventos relevantes.
