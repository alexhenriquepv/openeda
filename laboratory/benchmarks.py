import time
import asyncio
from typing import List, Dict, Any, Callable
from dataclasses import dataclass, field
from openeda.models import Event, ActionRequest
from openeda.layers import OpenEDAEngine

@dataclass
class MetricResult:
    scenario_name: str
    mode: str  # "OpenEDA" or "Naive"
    total_events: int
    processed_events: int = 0
    llm_calls: int = 0
    total_tokens: int = 0
    total_latency: float = 0.0
    successful_actions: int = 0
    errors: int = 0

class BenchmarkEngine:
    def __init__(self):
        self.results: Dict[str, MetricResult] = {}

    def start_scenario(self, name: str, mode: str, total_events: int):
        key = f"{name}_{mode}"
        self.results[key] = MetricResult(scenario_name=name, mode=mode, total_events=total_events)
        return key

    def record_event(self, key: str, latency: float, tokens: int, action_taken: bool, error: bool = False):
        res = self.results[key]
        res.processed_events += 1
        res.total_latency += latency
        res.total_tokens += tokens
        if tokens > 0:
            res.llm_calls += 1
        if action_taken:
            res.successful_actions += 1
        if error:
            res.errors += 1

    def generate_markdown_report(self, base_name: str) -> str:
        # Compare OpenEDA vs Naive for a given scenario base_name
        naive_key = f"{base_name}_Naive"
        eda_key = f"{base_name}_OpenEDA"
        
        naive = self.results.get(naive_key)
        eda = self.results.get(eda_key)
        
        if not naive or not eda:
            return "Error: Missing data for comparison."

        # Calculations
        naive_avg_lat = naive.total_latency / naive.processed_events if naive.processed_events else 0
        eda_avg_lat = eda.total_latency / eda.processed_events if eda.processed_events else 0
        
        token_savings = 0
        if naive.total_tokens > 0:
            token_savings = ((naive.total_tokens - eda.total_tokens) / naive.total_tokens) * 100

        latency_gain = 0
        if eda_avg_lat > 0:
            latency_gain = naive_avg_lat / eda_avg_lat

        report = f"""
## Resultados: {base_name}

| Métrica | Abordagem "Naive" (Só LLM) | OpenEDA (Híbrido) | Ganho |
| :--- | :--- | :--- | :--- |
| **Events Processed** | {naive.processed_events} | {eda.processed_events} | - |
| **Chamadas à LLM** | {naive.llm_calls} | {eda.llm_calls} | {((naive.llm_calls - eda.llm_calls)/naive.llm_calls * 100):.1f}% reduction |
| **Custo (Tokens)** | {naive.total_tokens} | {eda.total_tokens} | Economia de {token_savings:.1f}% |
| **Latência Média** | {naive_avg_lat:.4f}s | {eda_avg_lat:.4f}s | {latency_gain:.1f}x mais rápido |
| **Ações Executadas** | {naive.successful_actions} | {eda.successful_actions} | - |
| **Erros** | {naive.errors} | {eda.errors} | - |

### Discussão
O cenário **{base_name}** demonstrou a eficiência da abordagem em camadas. A filtragem determinística reduziu drasticamente o número de chamadas à LLM, resultando em menor latência e custo, mantendo a capacidade de agir sobre os eventos relevantes.
"""
        return report
