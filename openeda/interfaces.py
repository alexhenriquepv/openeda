from typing import Protocol, List, Dict, Any
from .models import Event, TaskResult, ActionRequest

class ProcessingTask(Protocol):
    """
    Interface for determinstic processing tasks.
    """
    async def process(self, event: Event) -> TaskResult:
        ...

class ActionTask(Protocol):
    """
    Interface for external actions.
    """
    name: str
    description: str
    parameters_schema: Dict[str, Any]

    async def execute(self, params: Dict[str, Any]) -> Any:
        ...

class LLMProvider(Protocol):
    """
    Interface for the cognitive engine.
    """
    async def decide(self, context: str, available_tools: List[ActionTask]) -> List[ActionRequest]:
        ...

class RAGProvider(Protocol):
    """
    Interface for fetching external context.
    """
    async def retrieve(self, query: str) -> List[str]:
        ...

class HistoryProvider(Protocol):
    """
    Interface for recording and retrieving execution history.
    """
    async def add(self, entry: Dict[str, Any]):
        ...

    async def get_recent(self, limit: int = 5) -> List[Dict[str, Any]]:
        ...
