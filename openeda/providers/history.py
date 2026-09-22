import json
import aiofiles
from typing import List, Dict, Any
from datetime import datetime
from ..interfaces import HistoryProvider

class LocalFileHistoryProvider:
    def __init__(self, file_path: str = "history.jsonl"):
        self.file_path = file_path

    async def add(self, entry: Dict[str, Any]):
        entry["timestamp"] = datetime.now().isoformat()
        line = json.dumps(entry) + "\n"
        async with aiofiles.open(self.file_path, mode="a") as f:
            await f.write(line)

    async def get_recent(self, limit: int = 5) -> List[Dict[str, Any]]:
        try:
            entries = []
            async with aiofiles.open(self.file_path, mode="r") as f:
                # Read all lines and take the last 'limit'
                # For very large files, a reverse reading strategy would be better
                lines = await f.readlines()
                for line in lines[-limit:]:
                    try:
                        entries.append(json.loads(line))
                    except json.JSONDecodeError:
                        continue
            return entries
        except FileNotFoundError:
            return []
