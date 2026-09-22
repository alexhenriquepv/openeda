import asyncio
from typing import List, Dict, Any
from openeda.models import Event, TaskResult, ActionRequest
from openeda.core import EventBus, TaskRegistry
from openeda.layers import OpenEDAEngine
from openeda.interfaces import ActionTask

# 1. Implement Concrete Processing Task
class MotionDetectionTask:
    async def process(self, event: Event) -> TaskResult:
        # Deterministic logic: check payload value
        intensity = event.payload.get("signal_strength", 0)
        is_intrusion = intensity > 50
        
        return TaskResult(
            features={
                "motion_detected": is_intrusion,
                "intensity": intensity
            },
            eligible_tools=["SoundAlarm"] if is_intrusion else []
        )

# 2. Implement Concrete Action Task
class SoundAlarmAction:
    @property
    def name(self): return "SoundAlarm"
    @property
    def description(self): return "Triggers the loud siren."
    @property
    def parameters_schema(self): return {"volume": "int"}

    async def execute(self, params: Dict[str, Any]):
        print(f"!!! ALARM SOUNDING !!! Volume: {params.get('volume', 10)}")

# 3. Implement Mock LLM
class MockLLM:
    async def decide(self, context: str, available_tools: List[ActionTask]) -> List[ActionRequest]:
        print(f"[MockLLM] Analyzing context...")
        # Simple heuristic for the mock
        if "motion_detected\": true" in context and any(t.name == "SoundAlarm" for t in available_tools):
            return [ActionRequest(
                tool_name="SoundAlarm",
                parameters={"volume": 100},
                reasoning="Motion detected with high confidence."
            )]
        return []

# 4. Main Driver
async def main():
    # Setup
    from dotenv import load_dotenv
    load_dotenv()
    
    bus = EventBus()
    registry = TaskRegistry()
    registry.register_processing_task("intruder_alert", MotionDetectionTask())
    registry.register_action_task(SoundAlarmAction())
    
    # Setup RAG
    from openeda.providers.rag import SimpleRAGProvider
    knowledge = {
        "intruder_alert": "Protocol: If intrusion is confirmed, trigger alarm at max volume immediately. Notify police.",
        "cam_01": "Location: Main Entrance Hallway."
    }
    rag = SimpleRAGProvider(knowledge)

    # Choose Provider
    import os
    api_key = os.environ.get("GEMINI_API_KEY")
    if api_key:
        print("[System] Using Gemini LLM Provider")
        from openeda.providers.gemini import GeminiLLMProvider
        llm = GeminiLLMProvider(api_key=api_key)
    else:
        print("[System] Using Mock LLM Provider (Set GEMINI_API_KEY to use real AI)")
        llm = MockLLM()
    
    engine = OpenEDAEngine(bus, registry, llm, rag=rag)
    
    # Start Engine in background
    asyncio.create_task(engine.start())
    
    # Simulate Event
    print("\n--- Simulating Event 1 (Low Intensity) ---")
    await bus.publish(Event(
        task_name="intruder_alert",
        source={"sensor_id": "cam_01"},
        payload={"signal_strength": 20} # Should not trigger
    ))
    
    await asyncio.sleep(2) # Wait for processing

    print("\n--- Simulating Event 2 (High Intensity) ---")
    await bus.publish(Event(
        task_name="intruder_alert",
        source={"sensor_id": "cam_01"},
        payload={"signal_strength": 85} # Should trigger alarm
    ))
    
    await asyncio.sleep(5) # Wait for processing (longer for API call)

if __name__ == "__main__":
    asyncio.run(main())
