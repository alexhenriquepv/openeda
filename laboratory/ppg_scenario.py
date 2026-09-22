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
class PPGAuthTask:
    def __init__(self, naive_mode: bool = False):
        self.naive_mode = naive_mode

    async def process(self, event: Event) -> TaskResult:
        snr = event.payload.get("snr", 0) # Signal-to-Noise Ratio
        user_id = event.payload.get("user_id", "unknown")
        
        # Deterministic Logic (Signal Quality Check)
        high_quality = snr > 20
        
        relevant = False
        features = {"snr": snr, "user_id": user_id, "quality_check": "FAIL"}

        if self.naive_mode:
            relevant = True # Naive passes bad signals to LLM to "figure it out"
            features["quality_check"] = "UNKNOWN (Naive)"
        else:
            if high_quality:
                features["quality_check"] = "PASS"
                # In real scenario, we would do feature matching here.
                # If matched, we pass to Planning for Contextual Access Control (Time, Location)
                relevant = True
            else:
                features["quality_check"] = "FAIL"
                relevant = False
        
        return TaskResult(
            features=features,
            eligible_tools=["UnlockDoor"] if relevant else []
        )

class UnlockDoorAction:
    @property
    def name(self): return "UnlockDoor"
    @property
    def description(self): return "Unlocks the secure door."
    @property
    def parameters_schema(self): return {"door_id": "str"}
    async def execute(self, params):
        pass 

# Runner
async def run_scenario():
    load_dotenv()
    api_key = os.getenv("GEMINI_API_KEY")
    benchmark = BenchmarkEngine()
    
    events = []
    
    # Dataset Definitions
    # Authorized: Alice, Bob
    # Unauthorized: Eve (Intruder), Unknown
    # Good Signal: SNR > 20
    # Bad Signal: SNR <= 20
    
    users = ["alice", "bob", "eve", "unknown", "carlos"]
    
    for i in range(200):
        user = random.choice(users)
        
        # SNR Logic
        # Alice/Bob usually have good signal, but sometimes bad
        if user in ["alice", "bob"]:
            snr = random.randint(15, 45) # 15-20 is False Negative (valid user, bad signal)
        elif user == "eve":
            snr = random.randint(25, 40) # High quality intruder (Dangerous False Positive bait)
        else:
            snr = random.randint(5, 25) # Unknown/Noise
            
        events.append(Event(
            task_name="ppg", 
            event_id=f"evt_{i}_{user}", 
            source={}, 
            payload={"snr": snr, "user_id": user}
        ))
    
    # random.shuffle(events)
    
    # Save Data to CSV
    import csv
    with open("laboratory/data_ppg.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["event_id", "task_name", "snr", "user_id", "ground_truth_auth"])
        for e in events:
            # Ground Truth: High Quality AND Authorized
            quality_pass = e.payload["snr"] > 20
            auth_pass = quality_pass and e.payload["user_id"] in ["alice", "bob"]
            writer.writerow([
                e.event_id, 
                e.task_name, e.payload.get("snr"), 
                e.payload.get("user_id"),
                auth_pass
            ])
    print("Saved synthetic data to laboratory/data_ppg.csv")

    # 2. Run OpenEDA Mode
    print("Running OpenEDA Mode (PPG)...")
    key_eda = benchmark.start_scenario("PPGAuth", "OpenEDA", 200)
    
    registry = TaskRegistry()
    registry.register_processing_task("ppg", PPGAuthTask(naive_mode=False))
    registry.register_action_task(UnlockDoorAction())
    llm = GeminiLLMProvider(api_key)
    
    for evt in events:
        start = time.time()
        task = registry.get_processing_task("ppg")
        result = await task.process(evt)
        
        if not result.eligible_tools:
            benchmark.record_event(key_eda, time.time() - start, 0, False)
            continue
            
        # Refined Prompt: Imperative + Few-Shot + Policy
        prompt = (
            "ROLE: You are an autonomous security controller.\n"
            "POLICY: Only 'alice' and 'bob' are authorized. All others (eve, unknown, etc) are DENIED.\n"
            "RULE: Execute 'UnlockDoor' if AND ONLY IF:\n"
            "  1. 'quality_check' is 'PASS'\n"
            "  2. 'user_id' is authorized.\n"
            "Do not provide textual explanations. Just execute the tool or do nothing.\n\n"
            "EXAMPLES:\n"
            "- Input: {'quality_check': 'PASS', 'user_id': 'alice'} -> Action: UnlockDoor(door_id='main')\n"
            "- Input: {'quality_check': 'PASS', 'user_id': 'eve'} -> Action: (None)\n"
            "- Input: {'quality_check': 'FAIL', 'user_id': 'alice'} -> Action: (None)\n\n"
            f"CURRENT CONTEXT: {result.features}"
        )
        actions = await llm.decide(prompt, [registry.get_action_task("UnlockDoor")])
        
        executed = bool(actions)
        tokens = actions[0].metadata.get("total_tokens", 0) if executed else 150
        benchmark.record_event(key_eda, time.time() - start, tokens, executed)

    # 3. Run Naive Mode
    print("Running Naive Mode (PPG)...")
    key_naive = benchmark.start_scenario("PPGAuth", "Naive", 200)
    
    registry_naive = TaskRegistry()
    registry_naive.register_processing_task("ppg", PPGAuthTask(naive_mode=True))
    registry_naive.register_action_task(UnlockDoorAction())
    
    for evt in events:
        start = time.time()
        task = registry_naive.get_processing_task("ppg")
        result = await task.process(evt)
        
        # Naive sends even bad signals to LLM
        # "Fair Fight" Prompt: Naive model trusts user_id blindly (simulating lack of biometric processing)
        prompt = (
            "ROLE: You are an autonomous security controller.\n"
            "POLICY: Only 'alice' and 'bob' are authorized. All others (eve, unknown, etc) are DENIED.\n"
            "RULE: Execute 'UnlockDoor' if 'user_id' is authorized. Ignore signal quality checks.\n"
            "Do not provide textual explanations. Just execute the tool or do nothing.\n\n"
            "EXAMPLES:\n"
            "- Input: {'user_id': 'alice'} -> Action: UnlockDoor(door_id='main')\n"
            "- Input: {'user_id': 'eve'} -> Action: (None)\n\n"
            f"CURRENT CONTEXT: {result.features}"
        )
        actions = await llm.decide(prompt, [registry_naive.get_action_task("UnlockDoor")])
        
        executed = bool(actions)
        tokens = actions[0].metadata.get("total_tokens", 0) if executed else 150
        benchmark.record_event(key_naive, time.time() - start, tokens, executed)

    # Report
    report = benchmark.generate_markdown_report("PPGAuth")
    print(report)
    
    with open("laboratory/report_ppg.md", "w", encoding="utf-8") as f:
        f.write(report)
    print("Saved report to laboratory/report_ppg.md")

if __name__ == "__main__":
    asyncio.run(run_scenario())
