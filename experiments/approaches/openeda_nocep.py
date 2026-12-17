"""OpenEDA-NoCEP: native EventBus/OpenEDAEngine with cep_rule=None (every event triggers planning)."""
import asyncio
from approaches.openeda_cep import execute_with_cep
from protocol import require_public


def run(episode, llm):
    require_public(episode)
    return asyncio.run(execute_with_cep(episode, llm, rule=None, stage_prefix='openeda_nocep'))
