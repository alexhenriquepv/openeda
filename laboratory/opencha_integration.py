import os
import sys

# Inject opencha src into path
opencha_src = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "opencha", "src"))
if opencha_src not in sys.path:
    sys.path.append(opencha_src)

from typing import List, Any
try:
    from openCHA.tasks.task import BaseTask
    from openCHA.tasks.types import TASK_TO_CLASS
    from openCHA import openCHA
except ImportError:
    BaseTask = object
    openCHA = None

class EvaluateCASASTask(BaseTask):
    name: str = "evaluate_casas"
    chat_name: str = "EvaluateCASAS"
    description: str = "Evaluates a CASAS dataset sensory event string to determine if the patient requires intervention due to anomalies or errors."
    dependencies: List[str] = []
    inputs: List[str] = ["A string containing the JSON-like payload of a sensor event or window."]
    outputs: List[str] = ["A JSON string containing the decision and reasoning. E.g. {\"intervene\": true, \"reason\": \"Out of order\"}"]
    output_type: bool = False
    return_direct: bool = False

    def __init__(self, **data):
        super().__init__(**data)

    def _execute(self, inputs: List[Any]) -> str:
        # In a real OpenCHA environment, the orchestrator handles the LLM calls via prompts.
        # OpenCHA's architecture usually uses tools to fetch data and then the orchestrator synthesizes it.
        # But here, we just want to force a decision on the input stream.
        # We will use the Gemini API directly inside the task for deterministic evaluation 
        # or we could let the orchestrator do it. Since OpenCHA orchestrator is conversational,
        # we will just wrap the LLM call here to act as the "cognitive tool" for health evaluation.
        
        import google.generativeai as genai
        import json
        import time
        
        event_str = str(inputs[0])
        model = genai.GenerativeModel("gemini-3.8-flash")
        
        prompt = f"""
        You are a proactive Conversational Health Agent tool.
        Review the following sensory event from an elderly patient with Parkinson's:
        {event_str}
        
        Decide if you need to intervene. Look for out of order actions, interruptions, or explicitly labeled errors.
        Return ONLY valid JSON: {{"intervene": true/false, "reason": "why"}}
        """
        
        try:
            start_t = time.time()
            response = model.generate_content(prompt)
            latency = time.time() - start_t
            
            # Simple heuristic for token usage since we might not have exact counts easily here
            # or we can extract from response.usage_metadata
            try:
                in_tokens = response.usage_metadata.prompt_token_count
                out_tokens = response.usage_metadata.candidates_token_count
            except Exception:
                in_tokens = len(prompt) // 4
                out_tokens = len(response.text) // 4
                
            return json.dumps({
                "raw_response": response.text,
                "latency": latency,
                "in_tokens": in_tokens,
                "out_tokens": out_tokens
            })
        except Exception as e:
            return json.dumps({
                "error": str(e),
                "intervene": False,
                "latency": 0,
                "in_tokens": 0,
                "out_tokens": 0
            })

def setup_opencha():
    if openCHA is None:
        raise ImportError("openCHA framework could not be loaded.")
        
    # Inject our task into the OpenCHA task registry
    if "evaluate_casas" not in TASK_TO_CLASS:
        # TaskType is an enum in OpenCHA, we have to bypass strict typing or patch it
        from openCHA.tasks.task_types import TaskType
        # We can dynamically add to Enum or just force the dict
        # Force injecting
        TASK_TO_CLASS["evaluate_casas"] = EvaluateCASASTask
        
    # Return the orchestrator instance
    return openCHA(tasks=["evaluate_casas"])
