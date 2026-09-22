import os
import zipfile
import re
from datetime import datetime
from typing import Iterator, Dict, Any, Tuple
from openeda.models import Event

class CASASStreamIngestor:
    def __init__(self, data_path: str):
        self.data_path = data_path
        self.ground_truth = []

    def _parse_line(self, line: str) -> Tuple[Event, bool]:
        """
        Parses a line from the master file and returns an Event and a boolean indicating if it's a ground truth event.
        Expected format: Date \t Time \t [Contexts] \t Payload
        """
        parts = line.strip().split('\t')
        if len(parts) < 3:
            return None, False
        
        date_str = parts[0].strip()
        time_str = parts[1].strip()
        
        # Parse context block like "[6 Activities:2][Medication:2]"
        context_str = parts[2].strip()
        
        # Payload might be missing or empty
        payload_str = parts[3].strip() if len(parts) > 3 else ""

        # Construct timestamp
        try:
            timestamp = datetime.strptime(f"{date_str} {time_str}", "%Y-%m-%d %H:%M:%S.%f")
        except ValueError:
            try:
                timestamp = datetime.strptime(f"{date_str} {time_str}", "%Y-%m-%d %H:%M:%S")
            except ValueError:
                timestamp = datetime.now()

        # Extract contexts
        contexts = re.findall(r'\[(.*?)\]', context_str)
        task_name = "Unknown"
        if contexts:
            # Usually the second context is the main task, e.g. "Medication:2"
            if len(contexts) > 1:
                task_name = contexts[1].split(':')[0].strip()
            else:
                task_name = contexts[0].split(':')[0].strip()

        # Identify ground truth (e.g. out of order, interruptions, anomalies)
        # Using simple heuristics based on common labels or explicit anomalies
        is_ground_truth = False
        gt_keywords = ['error', 'interruption', 'out of order', 'early', 'late', 'ie']
        combined_text = (context_str + " " + payload_str).lower()
        if any(kw in combined_text for kw in gt_keywords):
            is_ground_truth = True

        event = Event(
            task_name=task_name,
            source={"dataset": "CASAS", "file": os.path.basename(self.data_path)},
            timestamp=timestamp,
            payload={
                "contexts": contexts,
                "raw_payload": payload_str,
                "original_line": line.strip()
            }
        )

        return event, is_ground_truth

    def read_stream(self) -> Iterator[Event]:
        """
        Yields events from the zip file or text file.
        """
        self.ground_truth = []
        
        if self.data_path.endswith('.zip'):
            with zipfile.ZipFile(self.data_path, 'r') as z:
                # Assuming the main text file is the first .txt file
                txt_files = [f for f in z.namelist() if f.endswith('.txt') and 'master' in f.lower()]
                if not txt_files:
                    txt_files = [f for f in z.namelist() if f.endswith('.txt')]
                
                if not txt_files:
                    raise ValueError(f"No text file found in zip: {self.data_path}")

                target_file = txt_files[0]
                with z.open(target_file) as f:
                    for line_bytes in f:
                        line_str = line_bytes.decode('utf-8', errors='ignore')
                        event, is_gt = self.parse_and_track(line_str)
                        if event:
                            yield event
        else:
            with open(self.data_path, 'r', encoding='utf-8', errors='ignore') as f:
                for line in f:
                    event, is_gt = self.parse_and_track(line)
                    if event:
                        yield event

    def parse_and_track(self, line: str) -> Tuple[Event, bool]:
        event, is_gt = self._parse_line(line)
        if event and is_gt:
            self.ground_truth.append({
                "event_id": event.event_id,
                "timestamp": event.timestamp,
                "task_name": event.task_name,
                "details": event.payload.get("raw_payload", "")
            })
        return event, is_gt

    def get_ground_truth(self) -> list:
        return self.ground_truth

if __name__ == "__main__":
    # Simple test
    import sys
    if len(sys.argv) > 1:
        path = sys.argv[1]
    else:
        path = "../parkinson-dataset/2.zip"
    
    print(f"Testing ingestor on {path}")
    ingestor = CASASStreamIngestor(path)
    count = 0
    gt_count = 0
    for event in ingestor.read_stream():
        count += 1
        # Just print first 5
        if count <= 5:
            print(event)
    print(f"Total events parsed: {count}")
    print(f"Total ground truth events: {len(ingestor.get_ground_truth())}")
