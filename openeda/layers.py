import asyncio
import json
from typing import List
from .models import Event, TaskResult, DecisionContext, ActionRequest
from .core import EventBus, TaskRegistry
from .interfaces import LLMProvider, RAGProvider, HistoryProvider
from typing import Optional

class EventLayer:
    def __init__(self, bus: EventBus):
        self.bus = bus

    async def ingest(self, event: Event):
        # In a real scenario, this would validate schema and auth
        print(f"[EventLayer] Ingesting event: {event.event_id} ({event.task_name})")
        await self.bus.publish(event)

class ProcessingLayer:
    def __init__(self, registry: TaskRegistry, rag: Optional[RAGProvider] = None, history: Optional[HistoryProvider] = None):
        self.registry = registry
        self.rag = rag
        self.history = history
        self.task_buffers = {}

    async def process(self, event: Event) -> Optional[TaskResult]:
        from .cep_rules import CEPEngine
        task_name = event.task_name
        
        if task_name not in self.task_buffers:
            self.task_buffers[task_name] = []
            
        self.task_buffers[task_name].append(event)
        
        # Evaluate window with CEPEngine
        should_trigger = CEPEngine.evaluate(self.task_buffers[task_name])
        
        if not should_trigger:
            return None
            
        print(f"[ProcessingLayer] Window triggered for task: {task_name} with {len(self.task_buffers[task_name])} events")
        
        task = self.registry.get_processing_task(task_name)
        if not task:
            task = self.registry.get_processing_task("*")
            
        if not task:
            from .models import TaskResult
            result = TaskResult(features={"event_count": len(self.task_buffers[task_name]), "latest_event": event.payload})
        else:
            result = await task.process(event)
            
        # Clear buffer after processing
        self.task_buffers[task_name] = []
        
        # Enrich with RAG
        if self.rag:
            query = f"{event.task_name}: {event.payload}"
            result.knowledge = await self.rag.retrieve(query)
            
        # Enrich with History
        if self.history:
            recent_actions = await self.history.get_recent(5)
            result.history = recent_actions
            
        return result

class PlanningLayer:
    def __init__(self, llm: LLMProvider, registry: TaskRegistry):
        self.llm = llm
        self.registry = registry

    async def plan(self, result: TaskResult, event: Event) -> List[ActionRequest]:
        # Filter eligible tools
        all_tools = self.registry.get_all_action_tasks()
        available_tools = [
            t for name, t in all_tools.items() 
            if name in result.eligible_tools or not result.eligible_tools
        ]
        
        context_str = self._build_prompt(result, event)
        print(f"[PlanningLayer] Planning actions with {len(available_tools)} tools available")
        return await self.llm.decide(context_str, available_tools)

    def _build_prompt(self, result: TaskResult, event: Event) -> str:
        return json.dumps({
            "event_type": event.task_name,
            "features": result.features,
            "knowledge": result.knowledge,
            "history": result.history
        }, indent=2)

class ActionLayer:
    def __init__(self, registry: TaskRegistry, history: Optional[HistoryProvider] = None):
        self.registry = registry
        self.history = history

    async def execute(self, requests: List[ActionRequest]):
        for req in requests:
            task = self.registry.get_action_task(req.tool_name)
            if task:
                print(f"[ActionLayer] Executing tool: {req.tool_name} params={req.parameters}")
                await task.execute(req.parameters)
                
                # Record to History
                if self.history:
                    await self.history.add({
                        "tool": req.tool_name,
                        "parameters": req.parameters,
                        "reasoning": req.reasoning
                    })
            else:
                print(f"[ActionLayer] Error: Tool not found: {req.tool_name}")

class OpenEDAEngine:
    def __init__(self, bus: EventBus, 
                 registry: TaskRegistry, 
                 llm: LLMProvider, 
                 rag: Optional[RAGProvider] = None,
                 history: Optional[HistoryProvider] = None):
        self.bus = bus
        self.registry = registry
        self.event_layer = EventLayer(bus)
        self.processing_layer = ProcessingLayer(registry, rag, history)
        self.planning_layer = PlanningLayer(llm, registry)
        self.action_layer = ActionLayer(registry, history)

    async def start(self):
        print("OpenEDA Engine Started")
        while True:
            event = await self.bus.subscribe()
            try:
                # 1. Processing
                result = await self.processing_layer.process(event)
                
                if result is None:
                    continue
                
                # 2. Planning
                actions = await self.planning_layer.plan(result, event)
                
                # 3. Action
                await self.action_layer.execute(actions)
            except Exception as e:
                print(f"Error processing event loop: {e}")
