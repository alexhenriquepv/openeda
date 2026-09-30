import argparse
import asyncio
import os
import pathlib
import sys
import time
from dotenv import load_dotenv

# Carrega variáveis de ambiente
load_dotenv()

# Injeção de caminho para imports do projeto
CURRENT_DIR = pathlib.Path(__file__).resolve().parent
PROJECT_ROOT = CURRENT_DIR.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from laboratory.casas_stream_ingestor import CASASStreamIngestor
from laboratory.evaluation_metrics import EvaluationMetricsCollector
from laboratory.trace_logger import TraceLogger

from laboratory.runners import NaiveLLMRunner, OpenCHARunner, ContextAgentRunner, OpenEDARunner

# =====================================================================
# Função Principal (CLI)
# =====================================================================
async def main():
    parser = argparse.ArgumentParser(
        description="OpenEDA — Harness de Testes Comparativos de Arquiteturas para IoT em Saúde",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument(
        "--baseline",
        type=str,
        required=True,
        choices=["naive", "opencha", "contextagent", "openeda", "all"],
        help="Qual arquitetura avaliar ('all' executa todas em sequência)"
    )
    parser.add_argument(
        "--backend",
        type=str,
        default=None,
        choices=["gemini", "edge"],
        help="Backend LLM: 'gemini' (nuvem) ou 'edge' (Ollama local)"
    )
    parser.add_argument(
        "--dataset",
        type=str,
        required=True,
        help="Caminho para arquivo .zip ou diretório contendo arquivos do CASAS"
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Diretório onde serão salvos os relatórios (default: laboratory/results)"
    )
    parser.add_argument(
        "--ollama-url",
        type=str,
        default="http://localhost:11434",
        help="URL base do servidor Ollama"
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Limita o número de eventos a serem processados (0 = todos)"
    )
    parser.add_argument(
        "--trace-html",
        action="store_true",
        help="Gera um arquivo HTML com a timeline detalhada da execução (payload -> prompt -> LLM)"
    )

    args = parser.parse_args()

    results_dir = os.path.abspath(args.output_dir or os.path.join(CURRENT_DIR, "results"))
    os.makedirs(results_dir, exist_ok=True)

    # Lista de baselines a executar
    if args.baseline == "all":
        baselines_to_run = ["openeda", "contextagent", "opencha", "naive"]
    elif args.baseline == "contextagent":
        baselines_to_run = ["contextagent"]
    elif args.baseline == "edgellm":
        baselines_to_run = ["openeda"]
    else:
        baselines_to_run = [args.baseline]

    # Determina backend
    backend = args.backend
    if backend is None:
        backend = "edge" if args.baseline == "edgellm" else "gemini"


    model = "gemma3:1b" if backend == "edge" else "gemini-2.5-flash"

    for b in baselines_to_run:
        print("\n" + "=" * 60)
        print(f" Executando Baseline: {b.upper()} | Backend: {backend.upper()} | Modelo: {model}")
        print("=" * 60)

        experiment_name = f"{b}_{backend}_casas"

        trace_logger = TraceLogger(os.path.join(results_dir, f"{experiment_name}_trace.html")) if args.trace_html else None

        metrics = EvaluationMetricsCollector(output_dir=results_dir)
        ingestor = CASASStreamIngestor(args.dataset)

        if b == "naive":
            runner = NaiveLLMRunner(
                metrics, backend=backend, model_name=model,
                ollama_url=args.ollama_url, limit=args.limit,
                trace_logger=trace_logger
            )
        elif b == "opencha":
            runner = OpenCHARunner(
                metrics, backend=backend, model_name=model,
                ollama_url=args.ollama_url, limit=args.limit,
                trace_logger=trace_logger
            )
        elif b == "contextagent":
            runner = ContextAgentRunner(
                metrics, backend=backend, model_name=model,
                ollama_url=args.ollama_url, limit=args.limit,
                trace_logger=trace_logger
            )
        elif b == "openeda":
            runner = OpenEDARunner(
                metrics, backend=backend, model_name=model,
                ollama_url=args.ollama_url, limit=args.limit,
                trace_logger=trace_logger
            )
        else:
            raise ValueError(f"Baseline desconhecido: {b}")

        await runner.process_stream(ingestor)
        
        if trace_logger:
            trace_logger.save_html()

        # Exporta relatórios completos
        metadata = {
            "baseline": b,
            "backend": backend,
            "model": model,
            "dataset": os.path.basename(args.dataset),
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")
        }
        metrics.export_reports(experiment_name=experiment_name, metadata=metadata)

    print("\n[Harness] Todos os experimentos foram concluídos com sucesso!")
    print(f"[Harness] Resultados salvos em: {results_dir}")


if __name__ == "__main__":
    asyncio.run(main())
