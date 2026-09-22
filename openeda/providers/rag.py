from typing import List, Dict
from ..interfaces import RAGProvider

class SimpleRAGProvider:
    def __init__(self, knowledge_base: Dict[str, str]):
        self.kb = knowledge_base

    async def retrieve(self, query: str) -> List[str]:
        # Very simple keyword matching for demonstration
        results = []
        for key, value in self.kb.items():
            if key in query or any(word in query for word in key.split()):
                results.append(value)
        
        if not results:
            return ["No specific knowledge found for this event."]
        return results
