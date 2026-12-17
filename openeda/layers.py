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
        import time
        started = time.perf_counter()
        payload = event.payload if isinstance(event.payload, dict) else {}
        key = (payload.get("patient_id"), payload.get("session_id"),
               event.task_name, payload.get("activity_id", event.task_name))
        # A participant/session transition closes stale windows. The stream is ordered.
        scope = key[:2]
        if getattr(self, "_scope", scope) != scope:
            self.task_buffers.clear()
        self._scope = scope
        if payload.get("activity_start"):
            for stale in list(self.task_buffers):
                if stale[:3] == key[:3]:
                    self.task_buffers.pop(stale)
        window = self.task_buffers.setdefault(key, [])
        window.append(event)
        if len(window) > 2048:
            del window[:-2048]
        task = self.registry.get_processing_task(event.task_name) or self.registry.get_processing_task("*")
        # State must observe every event, including those filtered by CEP.
        result = await task.process(event) if task else TaskResult(
            features={"event_count": len(window), "latest_event": event.payload})
        should_trigger = CEPEngine.evaluate(window, rule=getattr(task, "cep_rule", None))
        if should_trigger or payload.get("activity_stop"):
            self.task_buffers.pop(key, None)
        processing_s = time.perf_counter() - started
        self.last_stage_timings = {"processing_s": processing_s, "rag_s": 0.0}
        if not should_trigger:
            return None
        if self.rag:
            started = time.perf_counter()
            current = result.features.get("current_event")
            query = json.dumps(current, ensure_ascii=False) if current else f"{event.task_name}: {payload.get('raw_payload', event.payload)}"
            scoped_retrieve = getattr(self.rag, "retrieve_for_event", None)
            if callable(scoped_retrieve):
                result.knowledge, result.retrieval_metadata = await scoped_retrieve(query, payload.get("patient_id"))
            else:
                result.knowledge = await self.rag.retrieve(query)
                result.retrieval_metadata = {"provider": type(self.rag).__name__, "scope_verified": False}
            self.last_stage_timings["rag_s"] = time.perf_counter() - started
        if self.history:
            recent_actions = await self.history.get_recent(5)
            result.history = [a for a in recent_actions if a.get("patient_id") == payload.get("patient_id")
                              and a.get("session_id") == payload.get("session_id")]
        result.stage_timings = dict(self.last_stage_timings)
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
        }, separators=(",", ":"))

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
