"""Single configuration point; independent of the archived CAB experiment."""
from pathlib import Path
ROOT = Path(__file__).resolve().parent
REPOSITORY = ROOT.parent
MODELS = {
    'gemini': {'provider': 'gemini', 'model': 'gemini-2.5-flash-lite', 'temperature': 0,
               'context_window': 65536, 'output_tokens': 768, 'input_price': 0.10, 'output_price': 0.40},
    'gemma': {'provider': 'ollama', 'model': 'gemma3:4b', 'temperature': 0,
              'context_window': 16384, 'output_tokens': 768, 'input_price': 0., 'output_price': 0.}
}
STRATEGY_TOKENS = 2048
CODE_TOKENS = 1024
MAX_LOGICAL_CALLS_PER_EPISODE = 3
MAX_TASKS_PER_EPISODE = 20
MAX_ATTEMPTS = 1800
MAX_TOKENS = 20000000
MAX_USD = 1.00
SEED = 42
