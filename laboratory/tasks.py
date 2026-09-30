import re
from typing import Dict, Any
from openeda.models import TaskResult, Event

class InterveneTask:
    name = "Intervene"
    description = "Intervene when patient makes an anomaly, error, or out-of-order action."
    parameters_schema = {"reason": "str"}

    async def execute(self, params: Dict[str, Any]):
        pass

class CASASProcessingTask:
    """
    Deterministic Processing Task for CASAS dataset.
    Extracts sensor interactions, tracks task duration, counts repetitions,
    and compresses raw sensory events into summarized state features.
    This fulfills the OpenEDA ProcessingLayer role, dramatically reducing
    the context size sent to the LLM.
    """
    def __init__(self):
        self.state = {}

    async def process(self, event: Event) -> TaskResult:
        patient_id = event.payload.get("patient_id", "unknown")
        task_name = event.task_name
        key = (patient_id, task_name)
        
        raw_payload = str(event.payload.get("raw_payload", ""))
        
        if key not in self.state:
            self.state[key] = {
                "event_count": 0,
                "objects_interacted": set(),
                "start_time": event.timestamp,
                "last_event_time": event.timestamp,
                "repeated_actions": 0,
                "last_sensor": None
            }
            
        st = self.state[key]
        st["event_count"] += 1
        st["last_event_time"] = event.timestamp
        
        # CASAS sensors often look like M01, D03, I05
        sensor_match = re.search(r'\b([A-Z]\d{2,3})\b', raw_payload)
        current_sensor = sensor_match.group(1) if sensor_match else "unknown"
        
        if current_sensor != "unknown":
            st["objects_interacted"].add(current_sensor)
            
        if st["last_sensor"] and current_sensor != "unknown" and current_sensor == st["last_sensor"]:
            st["repeated_actions"] += 1
            
        st["last_sensor"] = current_sensor
        
        duration = (st["last_event_time"] - st["start_time"]).total_seconds()
        
        features = {
            "task_duration_seconds": round(duration, 1),
            "total_sensor_events": st["event_count"],
            "unique_sensors_triggered": list(st["objects_interacted"]),
            "repetitive_actions_count": st["repeated_actions"],
            "current_sensor": current_sensor,
            "latest_raw_event": raw_payload
        }
        
        return TaskResult(features=features)
