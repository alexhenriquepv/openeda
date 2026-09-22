
## Resultados: PPGAuth

| Métrica | Abordagem "Naive" (Só LLM) | OpenEDA (Híbrido) | Ganho |
| :--- | :--- | :--- | :--- |
| **Events Processed** | 200 | 200 | - |
| **Chamadas à LLM** | 200 | 135 | 32.5% reduction |
| **Custo (Tokens)** | 50434 | 48391 | Economia de 4.1% |
| **Latência Média** | 1.3217s | 1.1233s | 1.2x mais rápido |
| **Ações Executadas** | 79 | 70 | - |
| **Erros** | 0 | 0 | - |

### Discussão
O cenário **PPGAuth** demonstrou a eficiência da abordagem em camadas. A filtragem determinística reduziu drasticamente o número de chamadas à LLM, resultando em menor latência e custo, mantendo a capacidade de agir sobre os eventos relevantes.
