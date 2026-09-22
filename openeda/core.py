import asyncio
from typing import Dict, Optional
from .models import Event
from .interfaces import ProcessingTask, ActionTask

class EventBus:
    def __init__(self):
        self._queue = asyncio.Queue()

    async def publish(self, event: Event):
        await self._queue.put(event)

    async def subscribe(self) -> Event:
        return await self._queue.get()

class TaskRegistry:
    def __init__(self):
        self._processing_tasks: Dict[str, ProcessingTask] = {}
        self._action_tasks: Dict[str, ActionTask] = {}

    def register_processing_task(self, name: str, task: ProcessingTask):
        self._processing_tasks[name] = task

    def get_processing_task(self, name: str) -> Optional[ProcessingTask]:
        return self._processing_tasks.get(name)

    def register_action_task(self, task: ActionTask):
        self._action_tasks[task.name] = task

    def get_action_task(self, name: str) -> Optional[ActionTask]:
        return self._action_tasks.get(name)
    
    def get_all_action_tasks(self) -> Dict[str, ActionTask]:
        return self._action_tasks
