import os
import sys
import json
import time
from typing import Any, Dict, Optional

# Inject openCHA source into sys.path so `from openCHA import openCHA` works
opencha_src = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "opencha", "src"))
if opencha_src not in sys.path:
    sys.path.insert(0, opencha_src)


def setup_opencha(
    backend: str = "gemini",
    model_name: Optional[str] = None,
    api_key: Optional[str] = None,
    ollama_url: str = "http://localhost:11434"
) -> Any:
    """
    Instantiates the real openCHA orchestrator using the GeminiLLM or EdgeLLM
    as its planner, depending on the requested backend.

    This ensures methodological fairness: OpenCHA is compared using the exact
    same backbone model as all other baselines (Gemini cloud or Ollama edge),
    while preserving its native Tree-of-Thought Planner and Orchestrator.
    """
    from openCHA import openCHA
    from openCHA.llms import LLMType

    backend = backend.lower()

    if backend == "gemini":
        llm_type = LLMType.GEMINI
        # GeminiLLM picks up the API key from env or kwarg
        if api_key:
            os.environ["GEMINI_API_KEY"] = api_key
    else:
        llm_type = LLMType.EDGE

    cha = openCHA(
        planner_llm=llm_type,
        response_generator_llm=llm_type,
        verbose=False
    )
    return cha


class OpenCHAAdapter:
    """
    Thin async adapter wrapping the synchronous openCHA.run() call.
    Used by OpenCHARunner so it matches the async interface of the other runners.
    """

    def __init__(self, cha_instance: Any, backend: str, model_name: str):
        self.cha = cha_instance
        self.backend = backend
        self.model_name = model_name

    async def run(self, prompt: str) -> Dict[str, Any]:
        """
        Runs the OpenCHA orchestrator for a given event string and returns a
        unified result dict compatible with our EvaluationMetricsCollector.
        """
        start_t = time.time()

        try:
            response = self.cha.run(
                query=prompt,
                available_tasks=["casas_proactive_assistance"],
                use_history=False
            )
            latency = time.time() - start_t
            response_text = str(response) if response else ""

            # Parse the decision from the response text
            intervene = "yes" in response_text.lower() or "intervene" in response_text.lower()

            # Attempt to extract a JSON block if the planner returned one
            try:
                json_start = response_text.find("{")
                json_end = response_text.rfind("}")
                if json_start != -1 and json_end != -1:
                    parsed = json.loads(response_text[json_start:json_end + 1])
                    intervene = bool(parsed.get("intervene", intervene))
                    response_text = parsed.get("reason", response_text)
            except Exception:
                pass

            return {
                "intervene": intervene,
                "reason": response_text,
                "latency": latency,
                "in_tokens": len(prompt) // 4,   # estimate; openCHA doesn't expose token counts
                "out_tokens": len(response_text) // 4
            }

        except Exception as e:
            latency = time.time() - start_t
            return {
                "intervene": False,
                "reason": f"OpenCHA Error: {e}",
                "latency": latency,
                "in_tokens": 0,
                "out_tokens": 0
            }
