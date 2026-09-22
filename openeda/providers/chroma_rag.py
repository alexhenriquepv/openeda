import os
import glob
from typing import List
from openeda.interfaces import RAGProvider
try:
    import chromadb
    from chromadb.config import Settings
except ImportError:
    chromadb = None

class ChromaRAGProvider(RAGProvider):
    def __init__(self, kb_path: str = "knowledge_base", db_path: str = ".chroma_db"):
        self.kb_path = kb_path
        self.db_path = db_path
        self.collection_name = "openeda_knowledge"
        
        if chromadb is None:
            print("[ChromaRAGProvider] Warning: chromadb is not installed. RAG will return empty results.")
            self.collection = None
            return
            
        self.client = chromadb.PersistentClient(path=self.db_path)
        
        # Try to get or create collection
        try:
            self.collection = self.client.get_collection(name=self.collection_name)
        except Exception:
            self.collection = self.client.create_collection(name=self.collection_name)
            self._index_documents()

    def _index_documents(self):
        """Indexes all markdown/text files in the knowledge base directory."""
        if not self.collection:
            return
            
        documents = []
        metadatas = []
        ids = []
        
        if not os.path.exists(self.kb_path):
            print(f"[ChromaRAGProvider] Knowledge base path {self.kb_path} does not exist.")
            return
            
        files = glob.glob(os.path.join(self.kb_path, "*.md")) + glob.glob(os.path.join(self.kb_path, "*.txt"))
        
        for i, filepath in enumerate(files):
            with open(filepath, 'r', encoding='utf-8') as f:
                content = f.read()
                
            # For simplicity, we index the whole file as one chunk. 
            # In a production system, we'd split into smaller chunks.
            documents.append(content)
            metadatas.append({"source": os.path.basename(filepath)})
            ids.append(f"doc_{i}")
            
        if documents:
            print(f"[ChromaRAGProvider] Indexing {len(documents)} documents into ChromaDB...")
            self.collection.add(
                documents=documents,
                metadatas=metadatas,
                ids=ids
            )

    async def retrieve(self, query: str, k: int = 2) -> List[str]:
        if not self.collection:
            return []
            
        results = self.collection.query(
            query_texts=[query],
            n_results=k
        )
        
        if not results or not results['documents'] or not results['documents'][0]:
            return []
            
        return results['documents'][0]
