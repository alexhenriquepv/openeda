from fastapi import FastAPI, BackgroundTasks, HTTPException
from contextlib import asynccontextmanager
import asyncio
from .models import Event
from .layers import OpenEDAEngine

def create_app(engine: OpenEDAEngine) -> FastAPI:
    
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        # Start the engine in the background when app starts
        task = asyncio.create_task(engine.start())
        yield
        # Cleanup if needed (task.cancel() etc)
    
    app = FastAPI(title="OpenEDA Ingress", lifespan=lifespan)

    @app.post("/events")
    async def ingest_event(event: Event, background_tasks: BackgroundTasks):
        """
        Ingest an event via HTTP.
        The event is validated by Pydantic against the Event schema.
        Input: JSON conforming to Event model.
        """
        # Publish to the bus asynchronously
        # We use background_tasks or just await publish depending on bus implementation
        # For InMemoryQueue, await is fast (just putting in queue)
        await engine.event_layer.ingest(event)
        
        return {"status": "accepted", "event_id": event.event_id}

    @app.get("/health")
    def health():
        return {"status": "ok"}

    return app
