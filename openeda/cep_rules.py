import re
from typing import List
from .models import Event

class CEPEngine:
    @staticmethod
    def evaluate(events: List[Event]) -> bool:
        """
        Avalia uma sequência de eventos sensoriais.
        Retorna True apenas quando a sequência atinge um fechamento de janela ou condição crítica
        (ex: STOP, anomalia explícita, erro, interrupção, timeout).
        """
        if not events:
            return False

        latest_event = events[-1]
        
        # Extrai a carga útil de sensores sem incluir chaves como 'patient_id'
        if isinstance(latest_event.payload, dict):
            raw = str(latest_event.payload.get("raw_payload", "")) + " " + " ".join(latest_event.payload.get("contexts", []))
        else:
            raw = str(latest_event.payload)

        raw_upper = raw.upper()

        # 1. Gatilho de fim de atividade (STOP)
        if "STOP" in raw_upper:
            return True

        # 2. Gatilhos de interrupções, anomalias e erros explícitos
        if "INTERRUPTION" in raw_upper or "ERROR" in raw_upper or "MICROSLIP" in raw_upper:
            return True

        # 3. Fora de sequência, desvio temporal ou marcador CASIT/CASAS 'IE' (Interruption Error)
        if "OUT OF ORDER" in raw_upper:
            return True
            
        if re.search(r'\b(IE|EARLY|LATE)\b', raw_upper):
            return True

        # 4. Timeout da tarefa (se a janela de eventos se estender por mais de 30 minutos)
        if len(events) > 1:
            duration = (latest_event.timestamp - events[0].timestamp).total_seconds()
            if duration > 1800:
                return True

        return False
