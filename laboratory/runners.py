import os
import time
import json
import httpx
import pathlib
from typing import Tuple, Optional

from laboratory.casas_stream_ingestor import CASASStreamIngestor
from laboratory.evaluation_metrics import EvaluationMetricsCollector
from laboratory.opencha_integration import setup_opencha, OpenCHAAdapter
from openeda.core import TaskRegistry
from openeda.layers import ProcessingLayer, PlanningLayer
from openeda.providers.chroma_rag import ChromaRAGProvider
from openeda.providers.gemini import GeminiLLMProvider
from laboratory.tasks import InterveneTask, CASASProcessingTask

CURRENT_DIR = pathlib.Path(__file__).resolve().parent

class BaseRunner:
    """Classe base para todos os runners de arquitetura."""
    def __init__(
        self,
        metrics: EvaluationMetricsCollector,
        backend: str = "gemini",
        model_name: Optional[str] = None,
        ollama_url: str = "http://localhost:11434",
        limit: int = 0,
        trace_logger=None
    ):
        self.metrics = metrics
        self.backend = backend.lower()
        self.ollama_url = ollama_url
        self.limit = limit
        self.trace_logger = trace_logger
        self.api_key = os.getenv("GEMINI_API_KEY", "")

        if self.backend == "gemini":
            self.model_name = model_name or "gemini-2.5-flash"
            from google import genai
            self.gemini_client = genai.Client(api_key=self.api_key)
        else:
            self.model_name = model_name or "gemma3:1b"
            self.gemini_client = None

    def _check_ollama(self) -> bool:
        """Verifica se o servidor Ollama está acessível."""
        try:
            resp = httpx.get(f"{self.ollama_url}/api/tags", timeout=3)
            tags = resp.json()
            available = [m["name"] for m in tags.get("models", [])]
            model_base = self.model_name.split(":")[0]
            found = any(model_base in name for name in available)
            if not found:
                print(f"[Ollama] Aviso: modelo '{self.model_name}' não encontrado localmente.")
                print(f"[Ollama] Modelos disponíveis: {available}")
                print(f"[Ollama] Para baixar, execute: ollama pull {self.model_name}")
            return True
        except Exception as e:
            print(f"[Ollama] Erro ao conectar em {self.ollama_url}: {e}")
            print("[Ollama] Certifique-se de que o Ollama está rodando ('ollama serve').")
            return False

    async def _query_ollama(self, prompt: str) -> Tuple[str, float]:
        """Envia prompt ao Ollama local e retorna (texto_resposta, latencia_s)."""
        payload = {
            "model": self.model_name,
            "prompt": prompt,
            "stream": False,
            "options": {"temperature": 0.0, "num_predict": 12}
        }
        async with httpx.AsyncClient(timeout=60) as client:
            start_t = time.time()
            resp = await client.post(f"{self.ollama_url}/api/generate", json=payload)
            latency = time.time() - start_t
            data = resp.json()
            return data.get("response", "").strip(), latency

    async def _query_gemini(self, prompt: str) -> Tuple[str, float, int, int]:
        """Envia prompt ao Google Gemini API e retorna (texto_resposta, latencia_s, in_tokens, out_tokens)."""
        start_t = time.time()
        response = self.gemini_client.models.generate_content(
            model=self.model_name,
            contents=prompt
        )
        latency = time.time() - start_t
        text = response.text or ""
        try:
            in_tokens = response.usage_metadata.prompt_token_count
            out_tokens = response.usage_metadata.candidates_token_count
        except Exception:
            in_tokens = len(prompt) // 4
            out_tokens = len(text) // 4
        return text.strip(), latency, in_tokens, out_tokens

    async def process_stream(self, ingestor: CASASStreamIngestor):
        raise NotImplementedError


# =====================================================================
# 1. Arquitetura Naive LLM (Invocação direta evento-a-evento)
# =====================================================================
class NaiveLLMRunner(BaseRunner):
    """
    Abordagem ingênua (Naive): submete cada evento sensorial individual diretamente ao LLM/SLM.
    Não possui filtragem CEP temporal nem injeção de conhecimento (RAG).
    Gera alto volume de chamadas, alta latência acumulada e custo financeiro na nuvem.
    """

    async def process_stream(self, ingestor: CASASStreamIngestor):
        print(f"[NaiveLLM] Processando fluxo (Backend: {self.backend}, Modelo: {self.model_name})...")
        if self.backend == "edge" and not self._check_ollama():
            return

        count = 0
        for event in ingestor.read_stream():
            count += 1
            if self.limit and count > self.limit:
                print(f"[NaiveLLM] Limite de {self.limit} eventos atingido.")
                break

            payload_str = str(event.payload.get("raw_payload", ""))
            event_id = event.event_id
            patient_id = event.payload.get("patient_id", "")
            task_name = event.task_name

            true_label = any(kw in (payload_str + " " + task_name).lower() for kw in ['error', 'interruption', 'out of order', 'microslip', 'wrong', 'early', 'late'])

            prompt = (
                f"Review this IoT sensor event for an elderly patient: {payload_str} (Task: {task_name}). "
                "Is there an anomaly, error, or safety issue requiring immediate intervention? "
                "Reply with exactly YES or NO."
            )

            try:
                if self.backend == "gemini":
                    response_text, latency, in_tokens, out_tokens = await self._query_gemini(prompt)
                else:
                    response_text, latency = await self._query_ollama(prompt)
                    in_tokens, out_tokens = 0, 0

                predicted_label = "YES" in response_text.upper()
                
                if self.trace_logger:
                    self.trace_logger.log_interaction("Naive", payload_str, prompt, response_text, latency)

                self.metrics.add_operational_metric(latency_s=latency, input_tokens=in_tokens, output_tokens=out_tokens)
                self.metrics.add_proactive_prediction(
                    true_label=true_label,
                    predicted_label=predicted_label,
                    event_id=event_id,
                    patient_id=patient_id,
                    task_name=task_name,
                    details=payload_str,
                    reasoning=response_text
                )

                if predicted_label:
                    self.metrics.add_tool_call(
                        expected_tool="Intervene" if true_label else "None",
                        predicted_tool="Intervene",
                        args_valid=True,
                        event_id=event_id,
                        patient_id=patient_id,
                        task_name=task_name
                    )
                elif true_label:
                    self.metrics.add_tool_call(
                        expected_tool="Intervene",
                        predicted_tool="None",
                        args_valid=False,
                        event_id=event_id,
                        patient_id=patient_id,
                        task_name=task_name
                    )

            except Exception as e:
                print(f"[NaiveLLM] Erro na inferência: {e}")


# =====================================================================
# 2. Arquitetura OpenCHA (Conversational Health Agent)
# =====================================================================
class OpenCHARunner(BaseRunner):
    """
    Abordagem Conversational Health Agent: utiliza orquestração orientada a diálogos e tarefas.
    Delega eventos para tarefas cognitivas de saúde sem janela temporal determinística.
    """

    async def process_stream(self, ingestor: CASASStreamIngestor):
        print(f"[OpenCHA] Iniciando orquestrador OpenCHA real (Backend: {self.backend}, Modelo: {self.model_name})...")
        if self.backend == "edge" and not self._check_ollama():
            return

        # Instantiate the REAL openCHA orchestrator via our GeminiLLM or EdgeLLM
        cha_instance = setup_opencha(
            backend=self.backend,
            model_name=self.model_name,
            api_key=self.api_key,
            ollama_url=self.ollama_url
        )
        cha = OpenCHAAdapter(cha_instance, backend=self.backend, model_name=self.model_name)

        count = 0
        for event in ingestor.read_stream():
            count += 1
            if self.limit and count > self.limit:
                print(f"[OpenCHA] Limite de {self.limit} eventos atingido.")
                break

            payload_str = str(event.payload.get("raw_payload", ""))
            event_id = event.event_id
            patient_id = event.payload.get("patient_id", "")
            task_name = event.task_name

            true_label = any(kw in (payload_str + " " + task_name).lower() for kw in ['error', 'interruption', 'out of order', 'microslip', 'wrong', 'early', 'late'])

            event_summary = f"Patient: {patient_id}, Task: {task_name}, Details: {payload_str}"

            prompt = (
                f"Review this IoT sensor event for an elderly patient (Event Payload: {event_summary}). "
                "Is there an anomaly, error, or safety issue requiring immediate intervention? "
                "Reply with exactly YES or NO."
            )

            try:
                res = await cha.run(prompt)
                predicted_label = res.get("intervene", False)
                reason = res.get("reason", "")
                latency = res.get("latency", 0.0)
                in_tokens = res.get("in_tokens", 0)
                out_tokens = res.get("out_tokens", 0)
                
                if self.trace_logger:
                    self.trace_logger.log_interaction("OpenCHA", prompt, event_summary, str(res), latency)

                self.metrics.add_operational_metric(latency_s=latency, input_tokens=in_tokens, output_tokens=out_tokens)
                self.metrics.add_proactive_prediction(
                    true_label=true_label,
                    predicted_label=predicted_label,
                    event_id=event_id,
                    patient_id=patient_id,
                    task_name=task_name,
                    details=payload_str,
                    reasoning=reason
                )

                if predicted_label:
                    self.metrics.add_tool_call(
                        expected_tool="Intervene" if true_label else "None",
                        predicted_tool="Intervene",
                        args_valid=True,
                        event_id=event_id,
                        patient_id=patient_id,
                        task_name=task_name
                    )
                elif true_label:
                    self.metrics.add_tool_call(
                        expected_tool="Intervene",
                        predicted_tool="None",
                        args_valid=False,
                        event_id=event_id,
                        patient_id=patient_id,
                        task_name=task_name
                    )

            except Exception as e:
                print(f"[OpenCHA] Erro na execução: {e}")


# =====================================================================
# 3. Arquitetura ContextAgent (Perception Window Batching)
# =====================================================================
class ContextAgentRunner(BaseRunner):
    """
    Abordagem ContextAgent (Zhong et al., 2024 / Yang et al., 2024):
    Agrupa eventos sensoriais contínuos em janelas deslizantes de percepção (ex: batches de 5 eventos).
    Avalia a janela completa no LLM/SLM para decidir assistência proativa, sem regras determinísticas CEP ou RAG.
    """

    async def process_stream(self, ingestor: CASASStreamIngestor):
        print(f"[ContextAgent] Iniciando percepção em lote (Backend: {self.backend}, Modelo: {self.model_name})...")
        if self.backend == "edge" and not self._check_ollama():
            return

        window = []
        batch_size = 5
        count = 0

        for event in ingestor.read_stream():
            count += 1
            if self.limit and count > self.limit:
                print(f"[CASIT] Limite de {self.limit} eventos atingido.")
                break

            window.append(event)
            is_stop_event = "stop" in str(event.payload.get("raw_payload", "")).lower()

            if len(window) >= batch_size or is_stop_event:
                window_lines = [
                    f"- Event ID {e.event_id} (Patient {e.payload.get('patient_id','')}, Task {e.task_name}): {e.payload.get('raw_payload','')}"
                    for e in window
                ]
                window_str = "\n".join(window_lines)

                prompt = (
                    "Evaluate the following sensory perception window of events for an elderly patient:\n"
                    f"{window_str}\n"
                    "Does any event in this window require proactive intervention? Reply with exactly YES or NO."
                )

                try:
                    if self.backend == "gemini":
                        response_text, latency, in_tokens, out_tokens = await self._query_gemini(prompt)
                    else:
                        response_text, latency = await self._query_ollama(prompt)
                        in_tokens, out_tokens = 0, 0

                    predicted_label = "YES" in response_text.upper()
                    
                    if self.trace_logger:
                        self.trace_logger.log_interaction("CASIT", window_str, prompt, response_text, latency)

                    # Distribui métricas operacionais igualmente pela janela
                    per_event_latency = latency / len(window)
                    per_event_in = in_tokens // len(window)
                    per_event_out = out_tokens // len(window)

                    for e in window:
                        p_str = str(e.payload.get("raw_payload", ""))
                        t_name = e.task_name
                        e_true = any(kw in (p_str + " " + t_name).lower() for kw in ['error', 'interruption', 'out of order', 'microslip', 'wrong', 'early', 'late'])

                        self.metrics.add_operational_metric(
                            latency_s=per_event_latency,
                            input_tokens=per_event_in,
                            output_tokens=per_event_out
                        )
                        self.metrics.add_proactive_prediction(
                            true_label=e_true,
                            predicted_label=predicted_label,
                            event_id=e.event_id,
                            patient_id=e.payload.get("patient_id", ""),
                            task_name=e.task_name,
                            details=p_str,
                            reasoning=response_text
                        )

                        if predicted_label:
                            self.metrics.add_tool_call(
                                expected_tool="Intervene" if e_true else "None",
                                predicted_tool="Intervene",
                                args_valid=True,
                                event_id=e.event_id,
                                patient_id=e.payload.get("patient_id", ""),
                                task_name=e.task_name
                            )
                        elif e_true:
                            self.metrics.add_tool_call(
                                expected_tool="Intervene",
                                predicted_tool="None",
                                args_valid=False,
                                event_id=e.event_id,
                                patient_id=e.payload.get("patient_id", ""),
                                task_name=e.task_name
                            )

                except Exception as e:
                    print(f"[CASIT] Erro na inferência do lote: {e}")

                window = []

        # Processa resíduo final da janela se houver
        if window:
            for e in window:
                p_str = str(e.payload.get("raw_payload", ""))
                e_true = any(kw in p_str.lower() for kw in ['error', 'interruption', 'out of order'])
                self.metrics.add_proactive_prediction(
                    true_label=e_true,
                    predicted_label=False,
                    event_id=e.event_id,
                    patient_id=e.payload.get("patient_id", ""),
                    task_name=e.task_name,
                    details=p_str,
                    reasoning="Window closed without trigger"
                )


# =====================================================================
# 4. Arquitetura Proposta OpenEDA (CEP + RAG Clínico + Planejamento)
# =====================================================================
class OpenEDARunner(BaseRunner):
    """
    Arquitetura OpenEDA:
    1. Camada de Eventos: Ingestão contínua assíncrona.
    2. Camada de Processamento (CEP): Filtra determinística e temporalmente sequências de eventos.
       Eventos rotineiros não disparam o LLM (custo zero, latência desprezível).
    3. Recuperação de Conhecimento (RAG): Busca rubricas clínicas de tarefas em base vetorial ChromaDB.
    4. Camada de Planejamento:
       - No Gemini: Function Calling estruturado com schema de parâmetros.
       - Na Borda (Edge): SLM local (Gemma/Ollama) operando sobre o contexto enriquecido.
    """

    async def process_stream(self, ingestor: CASASStreamIngestor):
        print(f"[OpenEDA] Iniciando pipeline CEP + RAG + Planejamento (Backend: {self.backend}, Modelo: {self.model_name})...")
        if self.backend == "edge" and not self._check_ollama():
            return

        registry = TaskRegistry()
        registry.register_action_task(InterveneTask())
        registry.register_processing_task("*", CASASProcessingTask())

        # Caminho absoluto para a base de conhecimento
        kb_path = os.path.abspath(os.path.join(CURRENT_DIR, "..", "knowledge_base"))
        db_path = os.path.abspath(os.path.join(CURRENT_DIR, ".chroma_db"))
        rag = ChromaRAGProvider(kb_path=kb_path, db_path=db_path)
        processing_layer = ProcessingLayer(registry=registry, rag=rag)

        # Planejador no Gemini ou Edge
        if self.backend == "gemini":
            llm_provider = GeminiLLMProvider(api_key=self.api_key, model_name=self.model_name)
            planning_layer = PlanningLayer(llm=llm_provider, registry=registry)
        else:
            planning_layer = None

        count = 0
        for event in ingestor.read_stream():
            count += 1
            if self.limit and count > self.limit:
                print(f"[OpenEDA] Limite de {self.limit} eventos atingido.")
                break

            payload_str = str(event.payload.get("raw_payload", ""))
            event_id = event.event_id
            patient_id = event.payload.get("patient_id", "")
            task_name = event.task_name

            true_label = any(kw in (payload_str + " " + task_name).lower() for kw in ['error', 'interruption', 'out of order', 'microslip', 'wrong', 'early', 'late'])

            # Etapa 1 & 2: Processamento e Filtragem CEP + Enriquecimento RAG
            result = await processing_layer.process(event)

            if result is None:
                # Evento filtrado pelo CEP: não consome LLM (custo = 0, latência = 0)
                self.metrics.add_operational_metric(latency_s=0.001, input_tokens=0, output_tokens=0)
                self.metrics.add_proactive_prediction(
                    true_label=true_label,
                    predicted_label=False,
                    event_id=event_id,
                    patient_id=patient_id,
                    task_name=task_name,
                    details=payload_str,
                    reasoning="Filtered by CEP deterministic rules (no anomaly pattern)"
                )
                if true_label:
                    # Anomalia que o CEP não capturou
                    self.metrics.add_tool_call(
                        expected_tool="Intervene",
                        predicted_tool="None",
                        args_valid=False,
                        event_id=event_id,
                        patient_id=patient_id,
                        task_name=task_name
                    )
                continue

            # Se o CEP disparou, aciona o Planejamento enriquecido com RAG
            start_t = time.time()

            if self.backend == "gemini":
                actions = await planning_layer.plan(result, event)
                latency = time.time() - start_t
                predicted_label = len(actions) > 0

                in_tokens = 0
                out_tokens = 0
                for action in actions:
                    in_tokens += action.metadata.get("prompt_tokens", 250)
                    out_tokens += action.metadata.get("candidates_tokens", 50)
                if not actions:
                    in_tokens = 200
                    out_tokens = 10

                reasoning = actions[0].reasoning if actions else "OpenEDA Gemini decided NO_ACTION"
                
                if self.trace_logger:
                    context_str = json.dumps({
                        "task": event.task_name,
                        "features": result.features,
                        "clinical_knowledge": result.knowledge,
                    }, indent=2)
                    self.trace_logger.log_interaction("OpenEDA (Gemini)", payload_str, context_str, reasoning, latency)

            else:
                # Backend Edge (Ollama SLM)
                context_str = json.dumps({
                    "task": event.task_name,
                    "features": result.features,
                    "clinical_knowledge": result.knowledge,
                }, indent=2)

                prompt = (
                    "You are OpenEDA's edge planning agent for elderly patient health monitoring.\n"
                    f"Context Window & Clinical Knowledge:\n{context_str}\n"
                    "Based on the rubrics and sensor event, does this situation require proactive intervention? "
                    "Reply with exactly YES or NO."
                )

                response_text, latency = await self._query_ollama(prompt)
                predicted_label = "YES" in response_text.upper()
                in_tokens, out_tokens = 0, 0
                reasoning = response_text
                
                if self.trace_logger:
                    self.trace_logger.log_interaction("OpenEDA (Edge)", payload_str, prompt, response_text, latency)

            self.metrics.add_operational_metric(latency_s=latency, input_tokens=in_tokens, output_tokens=out_tokens)
            self.metrics.add_proactive_prediction(
                true_label=true_label,
                predicted_label=predicted_label,
                event_id=event_id,
                patient_id=patient_id,
                task_name=task_name,
                details=payload_str,
                reasoning=reasoning
            )

            if predicted_label:
                self.metrics.add_tool_call(
                    expected_tool="Intervene" if true_label else "None",
                    predicted_tool="Intervene",
                    args_valid=True,
                    event_id=event_id,
                    patient_id=patient_id,
                    task_name=task_name
                )
            elif true_label:
                self.metrics.add_tool_call(
                    expected_tool="Intervene",
                    predicted_tool="None",
                    args_valid=False,
                    event_id=event_id,
                    patient_id=patient_id,
                    task_name=task_name
                )
