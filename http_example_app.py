import uvicorn
from openeda.core import EventBus, TaskRegistry
from openeda.layers import OpenEDAEngine
from openeda.server import create_app
from openeda.interfaces import ActionTask, TaskResult
from openeda.models import Event
import asyncio
from typing import Dict, Any

# Reusing components from example_app.py for consistency
# (In a real project, these would be imported from a shared module)
class MotionDetectionTask:
    async def process(self, event: Event) -> TaskResult:
        intensity = event.payload.get("signal_strength", 0)
        is_intrusion = intensity > 50
        return TaskResult(
            features={"motion_detected": is_intrusion, "intensity": intensity},
            eligible_tools=["SoundAlarm"] if is_intrusion else []
        )

class SoundAlarmAction:
    @property
    def name(self): return "SoundAlarm"
    @property
    def description(self): return "Triggers the loud siren."
    @property
    def parameters_schema(self): return {"volume": "int"}
    async def execute(self, params: Dict[str, Any]):
        print(f"!!! ALARM SOUNDING !!! Volume: {params.get('volume', 10)}")

class MockLLM:
    async def decide(self, context: str, available_tools: Any) -> Any:
        # Simple Logic for HTTP demo
        from openeda.models import ActionRequest
        if "motion_detected\": true" in context:
            return [ActionRequest(tool_name="SoundAlarm", parameters={"volume": 90}, reasoning="HTTP Trigger")]
        return []

def main():
    # Setup
    bus = EventBus()
    registry = TaskRegistry()
    registry.register_processing_task("intruder_alert", MotionDetectionTask())
    registry.register_action_task(SoundAlarmAction())
    
    # Setup RAG (from example_app)
    from openeda.providers.rag import SimpleRAGProvider
    knowledge = {
        "intruder_alert": "Protocol: If intrusion is confirmed, trigger alarm at max volume immediately. Notify police.",
        "cam_01": "Location: Main Entrance Hallway."
    }
    rag = SimpleRAGProvider(knowledge)

    # Setup History
    from openeda.providers.history import LocalFileHistoryProvider
    history = LocalFileHistoryProvider("execution_history.jsonl")

    # Engine
    engine = OpenEDAEngine(bus, registry, MockLLM(), rag=rag, history=history)
    
    # App
    app = create_app(engine)
    
    print("Starting OpenEDA HTTP Server on http://localhost:8000")
    print("Send events to POST /events")
    
    # We run uvicorn programmatically
    uvicorn.run(app, host="0.0.0.0", port=8000)

if __name__ == "__main__":
    main()
