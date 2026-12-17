from pydantic import BaseModel, Field
from typing import Dict, Any, List, Optional
from datetime import datetime
import uuid

class Event(BaseModel):
    """
    Represents an immutable record of a state change.
    """
    event_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    task_name: str
    source: Dict[str, Any]
    timestamp: datetime = Field(default_factory=datetime.now)
    payload: Any

class ActionRequest(BaseModel):
    """
    A decision to execute a specific tool.
    """
    tool_name: str
    parameters: Dict[str, Any]
    reasoning: str
    metadata: Dict[str, Any] = Field(default_factory=dict) # For token usage, latency, etc.
  # Added for auditability

class TaskResult(BaseModel):
    """
    The structured output of the ProcessingLayer.
    """
    features: Dict[str, Any]
    history: List[Dict[str, Any]] = Field(default_factory=list)
    eligible_tools: List[str] = Field(default_factory=list)
    retrieval_metadata: Dict[str, Any] = Field(default_factory=dict)
    stage_timings: Dict[str, float] = Field(default_factory=dict)
    knowledge: List[str] = Field(default_factory=list) # RAG context

class DecisionContext(BaseModel):
    """
    The context passed to the PlanningLayer.
    """
    task_result: TaskResult
    agent_metadata: Dict[str, Any] = Field(default_factory=dict)
