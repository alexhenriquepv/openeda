import json
import csv
import os
from typing import List, Dict, Any

class EvaluationMetricsCollector:
    def __init__(self, output_dir: str = "results"):
        self.output_dir = output_dir
        os.makedirs(self.output_dir, exist_ok=True)
        self.proactive_predictions = [] # dicts: {"true_label": bool, "predicted_label": bool}
        self.tool_calls = [] # dicts: {"expected_tool": str, "predicted_tool": str, "args_valid": bool}
        self.operational = [] # dicts: {"latency_s": float, "input_tokens": int, "output_tokens": int}
        
    def add_proactive_prediction(self, true_label: bool, predicted_label: bool):
        self.proactive_predictions.append({"true_label": true_label, "predicted_label": predicted_label})
        
    def add_tool_call(self, expected_tool: str, predicted_tool: str, args_valid: bool):
        self.tool_calls.append({"expected_tool": expected_tool, "predicted_tool": predicted_tool, "args_valid": args_valid})
        
    def add_operational_metric(self, latency_s: float, input_tokens: int, output_tokens: int):
        self.operational.append({"latency_s": latency_s, "input_tokens": input_tokens, "output_tokens": output_tokens})
        
    def calculate_metrics(self) -> Dict[str, Any]:
        # A. Proactive Assistance
        tp = sum(1 for p in self.proactive_predictions if p["true_label"] and p["predicted_label"])
        tn = sum(1 for p in self.proactive_predictions if not p["true_label"] and not p["predicted_label"])
        fp = sum(1 for p in self.proactive_predictions if not p["true_label"] and p["predicted_label"])
        fn = sum(1 for p in self.proactive_predictions if p["true_label"] and not p["predicted_label"])
        
        total_preds = len(self.proactive_predictions)
        acc_p = (tp + tn) / total_preds if total_preds > 0 else 0
        md = fn # Missed Detections
        fd = fp # False Detections
        
        # B. Tool Calling
        tool_tp = sum(1 for t in self.tool_calls if t["expected_tool"] == t["predicted_tool"] and t["expected_tool"] != "None")
        tool_fp = sum(1 for t in self.tool_calls if t["expected_tool"] != t["predicted_tool"] and t["predicted_tool"] != "None")
        tool_fn = sum(1 for t in self.tool_calls if t["expected_tool"] != "None" and t["predicted_tool"] == "None")
        
        precision = tool_tp / (tool_tp + tool_fp) if (tool_tp + tool_fp) > 0 else 0
        recall = tool_tp / (tool_tp + tool_fn) if (tool_tp + tool_fn) > 0 else 0
        f1_score = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
        
        valid_args_count = sum(1 for t in self.tool_calls if t["args_valid"])
        acc_args = valid_args_count / len(self.tool_calls) if self.tool_calls else 0
        
        # C. Operational Metrics
        avg_latency = sum(o["latency_s"] for o in self.operational) / len(self.operational) if self.operational else 0
        total_input_tokens = sum(o["input_tokens"] for o in self.operational)
        total_output_tokens = sum(o["output_tokens"] for o in self.operational)
        action_rate = sum(1 for p in self.proactive_predictions if p["predicted_label"]) / total_preds if total_preds > 0 else 0
        
        return {
            "proactive_assistance": {
                "acc_p": acc_p,
                "md": md,
                "fd": fd,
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
        
    def export_reports(self, experiment_name: str):
        metrics = self.calculate_metrics()
        
        # Save JSON
        json_path = os.path.join(self.output_dir, f"{experiment_name}_metrics.json")
        with open(json_path, 'w') as f:
            json.dump(metrics, f, indent=4)
            
        # Save CSV (Flattened)
        csv_path = os.path.join(self.output_dir, f"{experiment_name}_metrics.csv")
        flattened = {}
        for category, m_dict in metrics.items():
            for k, v in m_dict.items():
                flattened[f"{category}_{k}"] = v
                
        file_exists = os.path.exists(csv_path)
        with open(csv_path, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=flattened.keys())
            if not file_exists:
                writer.writeheader()
            writer.writerow(flattened)
            
        print(f"[EvaluationMetrics] Reports exported to {self.output_dir} for experiment: {experiment_name}")
