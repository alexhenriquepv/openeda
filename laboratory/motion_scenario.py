import asyncio
import time
import random
import os
from dotenv import load_dotenv
from openeda.core import EventBus, TaskRegistry
from openeda.layers import OpenEDAEngine, TaskResult
from openeda.models import Event
from openeda.providers.gemini import GeminiLLMProvider
from laboratory.benchmarks import BenchmarkEngine

# Tasks
class MotionDetectionTask:
    def __init__(self, naive_mode: bool = False):
        self.naive_mode = naive_mode

    async def process(self, event: Event) -> TaskResult:
        intensity = event.payload.get("signal_strength", 0)
        object_type = event.payload.get("object_type", "unknown")
        
        # Deterministic Logic
        # In Naive mode, we pass EVERYTHING to LLM (simulate no filter)
        # In OpenEDA mode, we filter logic
        
        relevant = False
        if self.naive_mode:
            relevant = True # Pass everything
        else:
            # Filter: Only high intensity AND likely human
            if intensity > 50 and object_type == "human":
                relevant = True
        
        features = {
            "motion_detected": True, 
            "intensity": intensity, 
            "object_type": object_type,
            "relevant": relevant
        }
        
        # If relevant, we allow tools. If not, empty list (LLM effectively skipped or sees no tools)
        # Actually, to simulate Naive "Calling LLM for everything", we must provide tools.
        # But if we want to SAVE tokens in OpenEDA, the PlanningLayer should skip calling LLM if no tools eligible?
        # OpenEDA Architecture: PlanningLayer calls decide().
        # If OpenEDA filters it out, we should ideally NOT call LLM.
        # Let's handle this in the Engine loop inside this script or assume eligible_tools=[] means no LLM call?
        # The current PlanningLayer ALWAYS calls LLM if called. 
        # So we need to tweak how we use it or just rely on 'eligible_tools' being empty.
        # But even with empty tools, LLM is called. 
        # Optimization: In OpenEDA, if 'eligible_tools' is empty, we return early?
        # Let's assume standard OpenEDA flow: Processing -> Result. 
        # If Result says "No tools", PlanningLayer typically still runs to check if it wants to say "No Action".
        # BUT, strictly speaking for "Filtering Efficiency", the ProcessingLayer should stop the flow.
        # We can simulate this by returning a result that indicates "Stop".
        # Current implementation doesn't support "Stop". 
        # So I will assume: if relevant=True, eligible_tools=['SoundAlarm']. Else [].
        
        return TaskResult(
            features=features,
            eligible_tools=["SoundAlarm"] if relevant else []
        )

class SoundAlarmAction:
    @property
    def name(self): return "SoundAlarm"
    @property
    def description(self): return "Triggers the loud siren."
    @property
    def parameters_schema(self): return {"volume": "int"}
    async def execute(self, params):
        pass # Mock execution

# Runner
async def run_scenario():
    load_dotenv()
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        print("Skipping: No GEMINI_API_KEY found.")
        return

    benchmark = BenchmarkEngine()
    
    # 1. Generate Data
    events = []
    
    # Dataset Definitions
    # Relevant: High Intensity (>50) + Human
    # Irrelevant: Low Intensity (<50) OR Non-Human
    
    object_types = ["human", "cat", "dog", "shadow", "vehicle", "fox"]
    
    for i in range(200):
        obj = random.choice(object_types)
        
        # Signal Strength Logic
        # Human: mostly high, but sometimes low (distant)
        if obj == "human":
            strength = random.randint(40, 100) # 40-50 will be False Negative if filter is >50
        elif obj == "vehicle":
            strength = random.randint(60, 100) # High signal, but irrelevant type
        elif obj == "dog":
            strength = random.randint(30, 60) # Some dogs trigger signal > 50 (False Positive bait)
        else:
            strength = random.randint(0, 45) # Cats, shadows usually low
            
        events.append(Event(
            task_name="motion", 
            event_id=f"evt_{i}_{obj}", 
            source={}, 
            payload={"signal_strength": strength, "object_type": obj}
        ))
    
    # random.shuffle(events) # Already random creation
    
    # Save Data to CSV
    import csv
    with open("laboratory/data_motion.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["event_id", "task_name", "signal_strength", "object_type", "ground_truth_relevant"])
        for e in events:
            # Ground Truth Logic for verification
            relevant = e.payload["signal_strength"] > 50 and e.payload["object_type"] == "human"
            writer.writerow([
                e.event_id, 
                e.task_name, 
                e.payload.get("signal_strength"), 
                e.payload.get("object_type"),
                relevant
            ])
    print("Saved synthetic data to laboratory/data_motion.csv")
    
    # 2. Run OpenEDA Mode
    print("Running OpenEDA Mode...")
    key_eda = benchmark.start_scenario("MotionDetection", "OpenEDA", 200)
    
    bus = EventBus()
    registry = TaskRegistry()
    registry.register_processing_task("motion", MotionDetectionTask(naive_mode=False))
    registry.register_action_task(SoundAlarmAction())
    llm = GeminiLLMProvider(api_key)
    
    # Custom Engine Loop to measure
    for evt in events:
        start = time.time()
        # Process
        task = registry.get_processing_task("motion")
        result = await task.process(evt)
        
        # In OpenEDA, if not relevant (no tools), we SKIP LLM
        if not result.eligible_tools:
            latency = time.time() - start
            benchmark.record_event(key_eda, latency, 0, False)
            continue
            
        # Plan
        actions = await llm.decide(f"Features: {result.features}", [registry.get_action_task("SoundAlarm")])
        
        # Measure
        latency = time.time() - start
        tokens = 0
        executed = False
        if actions:
            executed = True
            if actions[0].metadata:
                tokens = actions[0].metadata.get("total_tokens", 0)
        
        total_tokens = tokens if executed else 150 # Estimation for empty
        
        benchmark.record_event(key_eda, latency, total_tokens, executed)

    # 3. Run Naive Mode
    print("Running Naive Mode...")
    key_naive = benchmark.start_scenario("MotionDetection", "Naive", 200)
    
    registry_naive = TaskRegistry()
    registry_naive.register_processing_task("motion", MotionDetectionTask(naive_mode=True)) # Pass everything
    registry_naive.register_action_task(SoundAlarmAction())
    
    for evt in events:
        start = time.time()
        
        # Naive: Processing Layer passes everything
        task = registry_naive.get_processing_task("motion")
        result = await task.process(evt)
        
        # Naive: ALWAYS calls LLM
        # Refined Prompt: Explicit Policy (Fair Fight)
        prompt = (
            "ROLE: Security Officer.\n"
            "GOAL: Analyze motion sensor data.\n"
            "POLICY: Sound the alarm ONLY if 'object_type' is 'human'. IGNORE cats, dogs, vehicles, shadows.\n"
            "INSTRUCTION: If authorized, execute SoundAlarm. Otherwise, do nothing.\n"
            f"CONTEXT: {result.features}"
        )
        actions = await llm.decide(prompt, [registry_naive.get_action_task("SoundAlarm")])
        
        latency = time.time() - start
        executed = bool(actions)
        tokens = 0
        if executed and actions[0].metadata:
            tokens = actions[0].metadata.get("total_tokens", 0)
        
        total_tokens = tokens if executed else 150 # Estimation
        
        benchmark.record_event(key_naive, latency, total_tokens, executed)

    # Report
    report = benchmark.generate_markdown_report("MotionDetection")
    print(report)
    
    # Save to file in laboratory/
    with open("laboratory/report_motion.md", "w", encoding="utf-8") as f:
        f.write(report)
    print("Saved report to laboratory/report_motion.md")

if __name__ == "__main__":
    asyncio.run(run_scenario())
