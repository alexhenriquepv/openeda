"""Versioned, participant-scoped retrieval of synthetic experimental knowledge."""
import hashlib
import re
from pathlib import Path
from openeda.interfaces import RAGProvider
try:
    import chromadb
    from chromadb.config import Settings
except ImportError:
    chromadb = None

class ChromaRAGProvider(RAGProvider):
    index_version = 'synthetic-scoped-chunks-v2'

    def __init__(self, kb_path='knowledge_base', db_path='.chroma_db', *, client=None, embedding_function=None):
        self.kb_path = Path(kb_path)
        if not self.kb_path.is_dir():
            raise FileNotFoundError(self.kb_path)
        if client is None and chromadb is None:
            raise RuntimeError('chromadb is required for the RAG experiment; retrieval cannot be silently disabled')
        self.client = client if client is not None else chromadb.PersistentClient(path=str(db_path), settings=Settings(anonymized_telemetry=False))
        options = {'name': 'openeda_synthetic_scoped_v2'}
        if embedding_function is not None:
            options['embedding_function'] = embedding_function
        self.collection = self.client.get_or_create_collection(**options)
        self._index_documents()

    def _index_documents(self):
        rows = []
        for path in sorted(self.kb_path.iterdir()):
            if path.suffix not in ('.md', '.txt'):
                continue
            data = path.read_text(encoding='utf-8')
            checksum = hashlib.sha256(data.encode()).hexdigest()
            match = re.match(r'participant_(\d+)_', path.name)
            participant = match.group(1) if match else 'general'
            # Overlapping character chunks preserve short paragraph context with a bounded prompt.
            for index, offset in enumerate(range(0, len(data), 1050)):
                chunk = data[offset:offset + 1200]
                identifier = hashlib.sha256(f'{path.name}:{index}:{checksum}'.encode()).hexdigest()
                rows.append((identifier, chunk, {'source': path.name, 'sha256': checksum,
                            'chunk_index': index, 'participant_id': participant,
                            'provenance': 'synthetic_experimental', 'index_version': self.index_version}))
        if not rows:
            raise ValueError('The experimental knowledge base is empty')
        wanted = {r[0] for r in rows}
        old = self.collection.get(include=['metadatas'])
        stale = set(old.get('ids', [])) - wanted
        if stale:
            self.collection.delete(ids=sorted(stale))
        new = [r for r in rows if r[0] not in set(old.get('ids', []))]
        if new:
            self.collection.upsert(ids=[r[0] for r in new], documents=[r[1] for r in new],
                                   metadatas=[r[2] for r in new])
        self.document_manifest = {r[2]['source']: r[2]['sha256'] for r in rows}
        self.index_sha256 = hashlib.sha256(repr(sorted(self.document_manifest.items())).encode()).hexdigest()

    async def retrieve_for_event(self, query, patient_id, k=2):
        if patient_id is None:
            raise ValueError('Participant identity required for scoped RAG')
        where = {'$or': [{'participant_id': {'$eq': 'general'}},
                         {'participant_id': {'$eq': str(patient_id)}}]}
        # Avoid asking for more results than exist in this scope.
        eligible = self.collection.get(where=where, include=['metadatas'])
        if not eligible.get('ids'):
            raise ValueError('No eligible knowledge for this participant')
        results = self.collection.query(query_texts=[query], n_results=min(k, len(eligible['ids'])),
                                        where=where, include=['documents', 'metadatas', 'distances'])
        evidence, documents = [], []
        for identifier, doc, meta, distance in zip(results['ids'][0], results['documents'][0],
                results['metadatas'][0], results['distances'][0]):
            if meta['participant_id'] not in ('general', str(patient_id)):
                raise ValueError('RAG participant scope violation')
            documents.append(f'[SYNTHETIC experimental context; evidence {identifier}; source {meta["source"]}]\n{doc}')
            evidence.append({'id': identifier, **meta, 'distance': distance})
        return documents, {'provenance': 'synthetic_experimental', 'scope_verified': True,
                           'patient_id': str(patient_id), 'index_sha256': self.index_sha256,
                           'index_version': self.index_version, 'evidence': evidence}

    async def retrieve(self, query, k=2):
        # Unscoped callers may retrieve general rubrics only.
        documents, _ = await self.retrieve_for_event(query, 'general', k)
        return documents
