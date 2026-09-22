from typing import List
from .models import Event

class CEPEngine:
    @staticmethod
    def evaluate(events: List[Event]) -> bool:
        """
        Evaluates a sequence of events.
        Returns True if the sequence triggers a decision (e.g. STOP, anomaly, out of order).
        """
        if not events:
            return False
            
        latest_event = events[-1]
        payload_str = str(latest_event.payload).upper()
        
        # Trigger on STOP
        if "STOP" in payload_str:
            return True
            
        # Trigger on explicit interruptions or anomalies
        if "INTERRUPTION" in payload_str or "ERROR" in payload_str:
            return True
            
        # Add out-of-sequence detection logic here
        if "OUT OF ORDER" in payload_str or "EARLY" in payload_str or "LATE" in payload_str or "IE" in payload_str:
            return True
            
        # Trigger if task is taking too long (timeout)
        if len(events) > 1:
            duration = (latest_event.timestamp - events[0].timestamp).total_seconds()
            if duration > 1800: # 30 minutes timeout
                return True
                
        return False
