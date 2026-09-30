import json
import csv
import os
from typing import List, Dict, Any, Optional

class EvaluationMetricsCollector:
    """
    Coletor de métricas para avaliação comparativa de arquiteturas em IoT de saúde.
    Gera relatórios agregados (JSON e CSV resumo) e relatórios individuais tabulares (CSV detalhado)
    permitindo auditar cada evento de sensor e inspecionar causas de falsas detecções (FD).
    """

    def __init__(self, output_dir: str = "results"):
        self.output_dir = output_dir
        os.makedirs(self.output_dir, exist_ok=True)
        self.proactive_predictions: List[Dict[str, Any]] = [] # Registros individuais de predição
        self.tool_calls: List[Dict[str, Any]] = []            # Registros individuais de chamadas de ferramenta
        self.operational: List[Dict[str, Any]] = []           # Métricas de latência e consumo de tokens

    def add_proactive_prediction(
        self,
        true_label: bool,
        predicted_label: bool,
        event_id: str = "",
        patient_id: str = "",
        task_name: str = "",
        details: str = "",
        reasoning: str = ""
    ):
        """Registra a predição proativa para um evento específico."""
        if true_label and predicted_label:
            status = "True_Positive"
        elif not true_label and not predicted_label:
            status = "True_Negative"
        elif not true_label and predicted_label:
            status = "False_Positive (False Detection)"
        else:
            status = "False_Negative (Missing Detection)"

        self.proactive_predictions.append({
            "event_id": event_id,
            "patient_id": patient_id,
            "task_name": task_name,
            "details": details,
            "reasoning": reasoning,
            "true_label": true_label,
            "predicted_label": predicted_label,
            "evaluation_result": status
        })

    def add_tool_call(
        self,
        expected_tool: str,
        predicted_tool: str,
        args_valid: bool,
        event_id: str = "",
        patient_id: str = "",
        task_name: str = ""
    ):
        """Registra uma chamada de ferramenta/ação."""
        match = (expected_tool == predicted_tool) and (expected_tool != "None")
        self.tool_calls.append({
            "event_id": event_id,
            "patient_id": patient_id,
            "task_name": task_name,
            "expected_tool": expected_tool,
            "predicted_tool": predicted_tool,
            "args_valid": args_valid,
            "tool_match": match
        })

    def add_operational_metric(self, latency_s: float, input_tokens: int, output_tokens: int):
        """Registra métricas operacionais (latência e tokens consumidos)."""
        self.operational.append({
            "latency_s": latency_s,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens
        })

    def calculate_metrics(self) -> Dict[str, Any]:
        """Calcula métricas agregadas (Acc-P, MD, FD, Precision, Recall, F1, Latência, Tokens)."""
        # A. Proactive Assistance
        tp = sum(1 for p in self.proactive_predictions if p["true_label"] and p["predicted_label"])
        tn = sum(1 for p in self.proactive_predictions if not p["true_label"] and not p["predicted_label"])
        fp = sum(1 for p in self.proactive_predictions if not p["true_label"] and p["predicted_label"])
        fn = sum(1 for p in self.proactive_predictions if p["true_label"] and not p["predicted_label"])

        total_preds = len(self.proactive_predictions)
        acc_p = (tp + tn) / total_preds if total_preds > 0 else 0.0
        md = fn  # Missed Detections (Falsos Negativos)
        fd = fp  # False Detections (Falsos Positivos)

        # B. Tool Calling
        tool_tp = sum(1 for t in self.tool_calls if t["expected_tool"] == t["predicted_tool"] and t["expected_tool"] != "None")
        tool_fp = sum(1 for t in self.tool_calls if t["expected_tool"] != t["predicted_tool"] and t["predicted_tool"] != "None")
        tool_fn = sum(1 for t in self.tool_calls if t["expected_tool"] != "None" and t["predicted_tool"] == "None")

        precision = tool_tp / (tool_tp + tool_fp) if (tool_tp + tool_fp) > 0 else 0.0
        recall = tool_tp / (tool_tp + tool_fn) if (tool_tp + tool_fn) > 0 else 0.0
        f1_score = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0

        valid_args_count = sum(1 for t in self.tool_calls if t["args_valid"])
        acc_args = valid_args_count / len(self.tool_calls) if self.tool_calls else 0.0

        # C. Operational Metrics
        avg_latency = sum(o["latency_s"] for o in self.operational) / len(self.operational) if self.operational else 0.0
        total_input_tokens = sum(o["input_tokens"] for o in self.operational)
        total_output_tokens = sum(o["output_tokens"] for o in self.operational)
        action_rate = sum(1 for p in self.proactive_predictions if p["predicted_label"]) / total_preds if total_preds > 0 else 0.0

        return {
            "proactive_assistance": {
                "acc_p": acc_p,
                "md": md,
                "fd": fd,
                "tp": tp,
                "tn": tn,
                "total_evaluations": total_preds
            },
            "tool_calling": {
                "precision": precision,
                "recall": recall,
                "f1_score": f1_score,
                "acc_args": acc_args,
                "total_calls": len(self.tool_calls)
            },
            "operational": {
                "avg_latency_s": avg_latency,
                "total_input_tokens": total_input_tokens,
                "total_output_tokens": total_output_tokens,
                "action_rate": action_rate
            }
        }

    def export_reports(self, experiment_name: str, metadata: Optional[Dict[str, Any]] = None):
        """
        Exporta relatórios completos:
        1. JSON agregado ({experiment_name}_metrics.json)
        2. CSV detalhado evento-a-evento ({experiment_name}_detailed_records.csv)
        3. CSV resumo achatado ({experiment_name}_metrics.csv)
        4. Atualiza o manifesto central de resultados (results_manifest.json) para o dashboard dinâmico
        """
        metrics = self.calculate_metrics()

        # 1. Salva o JSON com os valores agregados
        json_path = os.path.join(self.output_dir, f"{experiment_name}_metrics.json")
        with open(json_path, 'w', encoding='utf-8') as f:
            json.dump(metrics, f, indent=4)

        # 2. Salva o CSV detalhado contendo todos os registros individuais
        csv_path = os.path.join(self.output_dir, f"{experiment_name}_detailed_records.csv")
        rows_to_write = self.proactive_predictions if self.proactive_predictions else [{"note": "No proactive predictions recorded"}]

        if rows_to_write:
            fieldnames = list(rows_to_write[0].keys())
            with open(csv_path, 'w', newline='', encoding='utf-8') as f:
                writer = csv.DictWriter(f, fieldnames=fieldnames)
                writer.writeheader()
                for row in rows_to_write:
                    writer.writerow(row)

        # 3. Salva o CSV resumo achatado (flattened metrics)
        summary_csv_path = os.path.join(self.output_dir, f"{experiment_name}_metrics.csv")
        flattened: Dict[str, Any] = {"experiment": experiment_name}
        for category, m_dict in metrics.items():
            for k, v in m_dict.items():
                flattened[f"{category}_{k}"] = v

        with open(summary_csv_path, 'w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=list(flattened.keys()))
            writer.writeheader()
            writer.writerow(flattened)

        # 4. Atualiza o manifesto central de resultados (results_manifest.json)
        self._update_manifest(experiment_name, metrics, metadata)

        print(f"[EvaluationMetrics] Agregado JSON exportado para {json_path}")
        print(f"[EvaluationMetrics] Registros individuais detalhados exportados para {csv_path}")
        print(f"[EvaluationMetrics] Resumo CSV exportado para {summary_csv_path}")

    def _update_manifest(self, experiment_name: str, metrics: Dict[str, Any], metadata: Optional[Dict[str, Any]] = None):
        """Mantém atualizado um índice central de todos os experimentos executados para o dashboard dinâmico."""
        manifest_path = os.path.join(self.output_dir, "results_manifest.json")
        manifest_data = {}
        if os.path.exists(manifest_path):
            try:
                with open(manifest_path, 'r', encoding='utf-8') as f:
                    manifest_data = json.load(f)
            except Exception:
                manifest_data = {}

        meta = metadata or {}
        entry = {
            "experiment_id": experiment_name,
            "baseline": meta.get("baseline", experiment_name),
            "backend": meta.get("backend", "unknown"),
            "model": meta.get("model", "unknown"),
            "dataset": meta.get("dataset", "unknown"),
            "metrics_json": f"{experiment_name}_metrics.json",
            "detailed_csv": f"{experiment_name}_detailed_records.csv",
            "summary_csv": f"{experiment_name}_metrics.csv",
            "summary": metrics
        }
        manifest_data[experiment_name] = entry

        with open(manifest_path, 'w', encoding='utf-8') as f:
            json.dump(manifest_data, f, indent=4)
        print(f"[EvaluationMetrics] Manifesto de resultados atualizado em {manifest_path}")