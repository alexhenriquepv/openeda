"""Original OpenEDA engine, event-by-event ADL ProcessingTask, end-only planning opportunity."""
import asyncio,contextlib,sys,time
from settings import REPOSITORY
sys.path.insert(0,str(REPOSITORY))
from openeda.core import EventBus,TaskRegistry
from openeda.layers import OpenEDAEngine,PlanningLayer
from openeda.models import Event,TaskResult,ActionRequest
from domain import ADLState
from protocol import SYSTEM,knowledge,parse,require_public,ACTION_TO_CLASS,ARGUMENT_SCHEMA
from actions import execute_registration,pipeline_status

class ProcessingTask:
    cep_rule=None
    def __init__(self):self.state=ADLState();self.processing_s=0.
    async def process(self,event):
        start=time.perf_counter()
        if not event.payload.get('end'):self.state.observe(event.payload['observation'])
        features={'episode_ended':bool(event.payload.get('end'))}
        if event.payload.get('end'):features.update(attributes=self.state.decision_attributes(),documentation=knowledge())
        self.processing_s+=time.perf_counter()-start
        return TaskResult(features=features)

class EndPlanning(PlanningLayer):
    async def plan(self,result,event):
        # Decision schedule, not CEP: every event is processed by the native engine.
        if not event.payload.get('end'):return []
        return await super().plan(result,event)

class LocalAction:
    description='Register a fixed activity locally; no external intervention.'
    parameters_schema=ARGUMENT_SCHEMA
    def __init__(self,name,llm,log):self.name=name;self.llm=llm;self.log=log
    async def execute(self,params):return execute_registration(self.name,params,self.llm,self.log)

class Provider:
    def __init__(self,llm):self.llm=llm;self.decision=None
    async def decide(self,context,available_tools):
        if {t.name for t in available_tools}!=set(ACTION_TO_CLASS):raise ValueError('Unexpected action registry')
        self.decision=parse(self.llm.generate([{'role':'system','content':SYSTEM},{'role':'user','content':context}],stage='openeda_decision'))
        if self.decision['action'] is None:return []
        return [ActionRequest(tool_name=self.decision['action'],parameters=self.decision['arguments'],reasoning='Shared closed-set HAR registration policy')]

async def execute(episode,llm):
    bus=EventBus();registry=TaskRegistry();task=ProcessingTask();provider=Provider(llm);actions=[]
    registry.register_processing_task('adl',task)
    for name in ACTION_TO_CLASS:registry.register_action_task(LocalAction(name,llm,actions))
    engine=OpenEDAEngine(bus,registry,provider);engine.planning_layer=EndPlanning(provider,registry)
    original=engine.processing_layer.process
    completion=asyncio.Queue()
    # Queue acknowledgements make original engine completion/error observable without
    # moving processing/planning responsibilities into the experimental runner.
    final=[False]
    async def processed(event):
        final[0]=bool(event.payload.get('end'))
        return await original(event)
    engine.processing_layer.process=processed
    for layer,method in [(engine.processing_layer,'process'),(engine.planning_layer,'plan'),(engine.action_layer,'execute')]:
        fn=getattr(layer,method)
        def observe(fn,last):
            async def wrapped(*args,**kwargs):
                try:
                    value=await fn(*args,**kwargs)
                    if last:await completion.put(None)
                    return value
                except BaseException as error:
                    await completion.put(error);raise
            return wrapped
        setattr(layer,method,observe(fn,method=='execute'))
    worker=asyncio.create_task(engine.start())
    try:
        for observation in episode['events']:
            await engine.event_layer.ingest(Event(task_name='adl',source={'dataset':'CASAS'},payload={'observation':observation}))
            status=await completion.get()
            if status is not None:raise status
        await engine.event_layer.ingest(Event(task_name='adl',source={'dataset':'CASAS'},payload={'end':True}))
        status=await completion.get()
        if status is not None:raise status
        if provider.decision is None:raise RuntimeError('No end decision')
        return {'decision':provider.decision,'derived':task.state.snapshot(),'processing_s':task.processing_s,'actions':actions,'status':pipeline_status(actions)}
    finally:
        worker.cancel()
        with contextlib.suppress(asyncio.CancelledError):await worker

def run(episode,llm):
    require_public(episode)
    return asyncio.run(execute(episode,llm))
