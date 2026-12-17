import re
from typing import List, Optional
from .models import Event
from .interfaces import CEPRule

class CEPEngine:
    @staticmethod
    def evaluate(events: List[Event], rule: Optional[CEPRule] = None) -> bool:
        """
        Avalia a sequência de eventos usando a regra CEP fornecida.
        Se nenhuma regra for definida (None), retorna True por padrão (disparo imediato).
        """
        if rule is not None:
            return rule.evaluate(events)
        return True
