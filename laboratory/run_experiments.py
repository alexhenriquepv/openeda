import argparse
import asyncio
import os
import json
import pathlib
import time
import httpx
from dotenv import load_dotenv

# Load env vars
load_dotenv()
api_key = os.getenv("GEMINI_API_KEY")
if not api_key:
    print("Warning: GEMINI_API_KEY not found in .env")

import google.generativeai as genai
if api_key:
    genai.configure(api_key=api_key)

from laboratory.casas_stream_ingestor import CASASStreamIngestor
from laboratory.evaluation_metrics import EvaluationMetricsCollector

# Import OpenEDA components
from openeda.core import EventBus, TaskRegistry
from openeda.layers import OpenEDAEngine, ProcessingLayer, PlanningLayer, ActionLayer
from openeda.providers.chroma_rag import ChromaRAGProvider
from openeda.providers.gemini import GeminiLLMProvider

class BaselineRunner:
    def __init__(self, metrics: EvaluationMetricsCollector):
        self.metrics = metrics

    async def process_stream(self, ingestor: CASASStreamIngestor):
        raise NotImplementedError

# Baseline 1: Naive LLM
class NaiveLLMRunner(BaselineRunner):
    async def process_stream(self, ingestor: CASASStreamIngestor):
        print("[NaiveLLM] Starting real stream processing via Gemini...")
        model = genai.GenerativeModel("gemini-3.8-flash")
        
        for event in ingestor.read_stream():
            payload_str = str(event.payload)
            true_label = "error" in payload_str.lower() or "interruption" in payload_str.lower()
            
            prompt = f"Review this IoT sensor event: {payload_str}. Is there an anomaly or error that requires intervention? Reply exactly with 'YES' or 'NO'."
            
            try:
                start_t = time.time()
                response = model.generate_content(prompt)
                latency = time.time() - start_t
                
                try:
                    in_tokens = response.usage_metadata.prompt_token_count
                    out_tokens = response.usage_metadata.candidates_token_count
                except:
                    in_tokens = len(prompt) // 4
                    out_tokens = 5
                
                predicted_label = "YES" in response.text.upper()
                
                self.metrics.add_operational_metric(latency_s=latency, input_tokens=in_tokens, output_tokens=out_tokens)
                self.metrics.add_proactive_prediction(true_label=true_label, predicted_label=predicted_label)
                if predicted_label:
                    self.metrics.add_tool_call("Intervene", "Intervene", True)
                    
            except Exception as e:
                print(f"[NaiveLLM] API Error: {e}")

# Baseline 2: OpenCHA
class OpenCHARunner(BaselineRunner):
    async def process_stream(self, ingestor: CASASStreamIngestor):
        print("[OpenCHA] Starting stream processing via openCHA orchestrator...")
        try:
            from laboratory.opencha_integration import setup_opencha
            cha = setup_opencha()
        except ImportError as e:
            print(f"[OpenCHA] Could not setup: {e}")
            return

        for event in ingestor.read_stream():
            payload_str = str(event.payload)
            true_label = "error" in payload_str.lower() or "interruption" in payload_str.lower()
            
            # Use CHA to run
            # The run method typically takes a user query
            query = f"Please use the evaluate_casas task to analyze this event: {payload_str}"
            start_t = time.time()
            try:
                # OpenCHA returns a string response
                cha_response = cha.run(query)
                latency = time.time() - start_t
                
                # Try to parse our task's embedded JSON if present, or just guess from response
                predicted_label = "true" in cha_response.lower() or "yes" in cha_response.lower()
                
                self.metrics.add_operational_metric(latency_s=latency, input_tokens=len(query)//4, output_tokens=len(cha_response)//4)
                self.metrics.add_proactive_prediction(true_label=true_label, predicted_label=predicted_label)
                if predicted_label:
                    self.metrics.add_tool_call("Intervene", "Intervene", True)
            except Exception as e:
                print(f"[OpenCHA] Execution Error: {e}")

# Baseline 3: ContextAgent
class ContextAgentRunner(BaselineRunner):
    async def process_stream(self, ingestor: CASASStreamIngestor):
        print("[ContextAgent] Starting Perception batching via LLM...")
        model = genai.GenerativeModel("gemini-3.8-flash")
        
        window = []
        batch_size = 5
        
        for event in ingestor.read_stream():
            window.append(event)
            
            if len(window) >= batch_size or ("stop" in str(event.payload).lower()):
                # Batch evaluation
                window_str = "\\n".join([str(e.payload) for e in window])
                true_label = any("error" in str(e.payload).lower() or "interruption" in str(e.payload).lower() for e in window)
                
                prompt = f"Evaluate the following perception window of events for an elderly patient:\\n{window_str}\\nDoes any event require proactive intervention? Reply YES or NO."
                
                try:
                    start_t = time.time()
                    response = model.generate_content(prompt)
                    latency = time.time() - start_t
                    
                    try:
                        in_tokens = response.usage_metadata.prompt_token_count
                        out_tokens = response.usage_metadata.candidates_token_count
                    except:
                        in_tokens = len(prompt) // 4
                        out_tokens = 5
                        
                    predicted_label = "YES" in response.text.upper()
                    
                    # For fairness, spread latency and tokens across the batch
                    for e in window:
                        self.metrics.add_operational_metric(latency_s=latency/len(window), input_tokens=in_tokens//len(window), output_tokens=out_tokens//len(window))
                        # Assign prediction to the batch
                        e_true = "error" in str(e.payload).lower() or "interruption" in str(e.payload).lower()
                        self.metrics.add_proactive_prediction(true_label=e_true, predicted_label=predicted_label)
                        if predicted_label:
                            self.metrics.add_tool_call("Intervene", "Intervene", True)
                except Exception as e:
                    print(f"[ContextAgent] API Error: {e}")
                
                window = [] # clear batch

# Baseline 4: Edge LLM (local SLM via Ollama)
class EdgeLLMRunner(BaselineRunner):
    """
    Simula a proposta do Cap. 6.3 da Qualificação: migração da Camada de
    Planejamento para a borda usando um SLM rodando localmente via Ollama.

    Mantém o mesmo pipeline de pré-processamento do OpenEDARunner (CEP + RAG)
    para isolar a única variável de interesse: cloud LLM vs. edge LLM.
    Latência medida é local (sem round-trip de rede), custo de tokens é zero.
    """

    def __init__(
        self,
        metrics: EvaluationMetricsCollector,
        model_name: str = "gemma3:1b",
        ollama_url: str = "http://localhost:11434",
    ):
        super().__init__(metrics)
        self.model_name = model_name
        self.ollama_url = ollama_url

    def _check_ollama(self) -> bool:
        """Verifica se o Ollama está rodando e o modelo está disponível."""
        try:
            resp = httpx.get(f"{self.ollama_url}/api/tags", timeout=3)
            tags = resp.json()
            available = [m["name"] for m in tags.get("models", [])]
            # Verifica prefixo para cobrir tags como "gemma3:1b" e "gemma3:1b-instruct"
            model_base = self.model_name.split(":")[0]
            if not any(model_base in name for name in available):
                print(f"[EdgeLLM] Modelo '{self.model_name}' não encontrado. Disponíveis: {available}")
                return False
            return True
        except Exception as e:
            print(f"[EdgeLLM] Ollama não está acessível em {self.ollama_url}: {e}")
            return False

    async def _query_ollama(self, prompt: str) -> tuple[str, float]:
        """
        Envia prompt ao Ollama e retorna (texto_resposta, latencia_s).
        Usa a API /api/generate com stream=False para medir latência total.
        """
        payload = {
            "model": self.model_name,
            "prompt": prompt,
            "stream": False,
            "options": {
                "temperature": 0.0,   # Determinístico para comparação justa
                "num_predict": 8,     # Apenas YES/NO — economiza tempo de geração
            },
        }
        async with httpx.AsyncClient(timeout=60) as client:
            start_t = time.time()
            resp = await client.post(f"{self.ollama_url}/api/generate", json=payload)
            latency = time.time() - start_t
            data = resp.json()
            return data.get("response", "").strip(), latency

    async def process_stream(self, ingestor: CASASStreamIngestor):
        print(f"[EdgeLLM] Iniciando com modelo local: {self.model_name} via {self.ollama_url}")

        if not self._check_ollama():
            print("[EdgeLLM] Abortando: Ollama indisponível ou modelo não encontrado.")
            print("[EdgeLLM] Instale com: ollama pull", self.model_name)
            return

        # Reutiliza o mesmo pipeline de pré-processamento do OpenEDARunner
        from openeda.core import EventBus, TaskRegistry
        from openeda.layers import ProcessingLayer
        from openeda.providers.chroma_rag import ChromaRAGProvider

        bus = EventBus()
        registry = TaskRegistry()
        rag = ChromaRAGProvider(kb_path="../knowledge_base")

        # Registra a mesma tool dummy para manter o registry consistente
        from openeda.interfaces import ActionTask
        class InterveneTask:
            name = "Intervene"
            description = "Intervene when patient makes an anomaly."
            parameters_schema = {"type": "object", "properties": {"reason": {"type": "string"}}}
            async def execute(self, params):
                pass
        registry.register_action_task(InterveneTask())

        processing_layer = ProcessingLayer(registry=registry, rag=rag)

        for event in ingestor.read_stream():
            # Etapa 1: CEP + RAG (idêntico ao OpenEDARunner)
            result = await processing_layer.process(event)
            if result is None:
                continue  # Evento filtrado pelo CEP — sem custo de inferência

            # Etapa 2: Inferência local com SLM
            context_str = str(result)
            prompt = (
                f"You are an IoT health monitoring assistant.\n"
                f"Context window from sensors: {context_str}\n"
                f"Does any event require immediate intervention for the patient? "
                f"Reply with exactly YES or NO."
            )

            try:
                response_text, latency = await self._query_ollama(prompt)
                predicted_label = "YES" in response_text.upper()

                true_label = (
                    "error" in str(event.payload).lower()
                    or "interruption" in str(event.payload).lower()
                )

                self.metrics.add_proactive_prediction(
                    true_label=true_label, predicted_label=predicted_label
                )
                # Tokens locais não têm custo de API; registramos 0 para diferenciar
                # nas métricas operacionais da comparação com os runners de nuvem.
                self.metrics.add_operational_metric(
                    latency_s=latency, input_tokens=0, output_tokens=0
                )
                if predicted_label:
                    self.metrics.add_tool_call("Intervene", "Intervene", True)

            except Exception as e:
                print(f"[EdgeLLM] Erro na inferência local: {e}")


# Proposed: OpenEDA
class OpenEDARunner(BaselineRunner):
    async def process_stream(self, ingestor: CASASStreamIngestor):
        print("[OpenEDA] Starting stream processing with real CEP, RAG, and LLM...")
        
        bus = EventBus()
        registry = TaskRegistry()
        rag = ChromaRAGProvider(kb_path="../knowledge_base")
        llm = GeminiLLMProvider(api_key=api_key, model_name="gemini-3.8-flash")
        
        # Register a dummy tool for LLM
        from openeda.models import ActionRequest
        from openeda.interfaces import ActionTask
        class InterveneTask:
            name = "Intervene"
            description = "Intervene when patient makes an anomaly."
            parameters_schema = {"type": "object", "properties": {"reason": {"type": "string"}}}
            async def execute(self, params):
                pass
        registry.register_action_task(InterveneTask())
        
        processing_layer = ProcessingLayer(registry=registry, rag=rag)
        planning_layer = PlanningLayer(llm=llm, registry=registry)
        
        for event in ingestor.read_stream():
            result = await processing_layer.process(event)
            if result is None:
                continue # Buffered by CEP
                
            start_t = time.time()
            actions = await planning_layer.plan(result, event)
            latency = time.time() - start_t
            
            true_label = "error" in str(event.payload).lower() or "interruption" in str(event.payload).lower()
            predicted_label = len(actions) > 0
            
            self.metrics.add_proactive_prediction(true_label=true_label, predicted_label=predicted_label)
            
            # Extract tokens safely
            in_tokens = 0
            out_tokens = 0
            for action in actions:
                in_tokens += action.metadata.get("in_tokens", 250)
                out_tokens += action.metadata.get("out_tokens", 50)
                
            if len(actions) == 0:
                in_tokens = 200
                out_tokens = 10
                
            self.metrics.add_operational_metric(latency_s=latency, input_tokens=in_tokens, output_tokens=out_tokens)
            
            for action in actions:
                self.metrics.add_tool_call("Intervene", action.tool_name, True)

async def main():
    parser = argparse.ArgumentParser(description="OpenEDA Validation Test Harness")
    parser.add_argument("--baseline", type=str, required=True, choices=["naive", "opencha", "contextagent", "openeda", "edgellm"], help="Which architecture to run")
    parser.add_argument("--edge-model", type=str, default="gemma3:1b", help="Nome do modelo Ollama para o baseline edgellm (default: gemma3:1b)")
    parser.add_argument("--ollama-url", type=str, default="http://localhost:11434", help="URL base do servidor Ollama (default: http://localhost:11434)")
    parser.add_argument("--dataset", type=str, required=True, help="Path to CASAS zip dataset")
    args = parser.parse_args()

    ingestor = CASASStreamIngestor(args.dataset)
    results_dir = str(pathlib.Path(__file__).parent / "results")
    metrics = EvaluationMetricsCollector(output_dir=results_dir)

    if args.baseline == "naive":
        runner = NaiveLLMRunner(metrics)
    elif args.baseline == "opencha":
        runner = OpenCHARunner(metrics)
    elif args.baseline == "contextagent":
        runner = ContextAgentRunner(metrics)
    elif args.baseline == "openeda":
        runner = OpenEDARunner(metrics)
    elif args.baseline == "edgellm":
        runner = EdgeLLMRunner(metrics, model_name=args.edge_model, ollama_url=args.ollama_url)

    await runner.process_stream(ingestor)
    
    metrics.export_reports(experiment_name=f"{args.baseline}_casas")

if __name__ == "__main__":
    asyncio.run(main())
