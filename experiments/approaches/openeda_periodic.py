"""OpenEDA-Periodic: fixed-interval (every 25 events + end) CEPRule over unchanged OpenEDA."""
import asyncio
from protocol import require_public
from approaches.openeda_cep import PERIODIC_INTERVAL, PeriodicCEPRule, execute_with_cep


def run(episode, llm):
    require_public(episode)
    return asyncio.run(
        execute_with_cep(episode, llm, PeriodicCEPRule(interval=PERIODIC_INTERVAL), stage_prefix='openeda_periodic')
    )
