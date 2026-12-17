"""OpenEDA-NoSP: OpenEDA engine preserving all layers without specialized processing."""
import asyncio, contextlib, sys, time
from settings import REPOSITORY
sys.path.insert(0, str(REPOSITORY))
from openeda.core import EventBus, TaskRegistry
from openeda.layers import OpenEDAEngine
from openeda.models import ActionRequest, Event, TaskResult
from protocol import ACTION_TO_CLASS, SYSTEM, knowledge, parse, require_public
from actions import pipeline_status
from approaches.openeda import EndPlanning, LocalAction


class NoSPProcessingTask:
    cep_rule = None

    def __init__(self):
        self.events = []
        self.processing_s = 0.0

    async def process(self, event):
        start = time.perf_counter()
        ended = bool(event.payload.get('end'))
        if not ended:
            self.events.append(dict(event.payload['observation']))
        features = {'episode_ended': ended}
        if ended:
            features.update(events=[e.copy() for e in self.events], documentation=knowledge())
        self.processing_s += time.perf_counter() - start
        return TaskResult(features=features)


class NoSPProvider:
    def __init__(self, llm):
        self.llm = llm
        self.decision = None

    async def decide(self, context, available_tools):
        if {t.name for t in available_tools} != set(ACTION_TO_CLASS):
            raise ValueError('Unexpected action registry')
        self.decision = parse(
            self.llm.generate(
                [{'role': 'system', 'content': SYSTEM}, {'role': 'user', 'content': context}],
                stage='openeda_nosp_decision',
            )
        )
        if self.decision['action'] is None:
            return []
        return [
            ActionRequest(
                tool_name=self.decision['action'],
                parameters=self.decision['arguments'],
                reasoning='Shared closed-set HAR registration policy',
            )
        ]


async def execute(episode, llm):
    bus = EventBus()
    registry = TaskRegistry()
    task = NoSPProcessingTask()
    provider = NoSPProvider(llm)
    actions = []
    registry.register_processing_task('adl', task)
    for name in ACTION_TO_CLASS:
        registry.register_action_task(LocalAction(name, llm, actions))
    engine = OpenEDAEngine(bus, registry, provider)
    engine.planning_layer = EndPlanning(provider, registry)
    completion = asyncio.Queue()
    for layer, method in [
        (engine.processing_layer, 'process'),
        (engine.planning_layer, 'plan'),
        (engine.action_layer, 'execute'),
    ]:
        fn = getattr(layer, method)

        def observe(fn, last):
            async def wrapped(*args, **kwargs):
                try:
                    value = await fn(*args, **kwargs)
                    if last:
                        await completion.put(None)
                    return value
                except BaseException as error:
                    await completion.put(error)
                    raise

            return wrapped

        setattr(layer, method, observe(fn, method == 'execute'))
    worker = asyncio.create_task(engine.start())
    try:
        for observation in episode['events']:
            await engine.event_layer.ingest(
                Event(task_name='adl', source={'dataset': 'CASAS'}, payload={'observation': observation})
            )
            status = await completion.get()
            if status is not None:
                raise status
        await engine.event_layer.ingest(Event(task_name='adl', source={'dataset': 'CASAS'}, payload={'end': True}))
        status = await completion.get()
        if status is not None:
            raise status
        if provider.decision is None:
            raise RuntimeError('No end decision')
        return {
            'decision': provider.decision,
            'derived': {},
            'processing_s': task.processing_s,
            'actions': actions,
            'status': pipeline_status(actions),
        }
    finally:
        worker.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await worker


def run(episode, llm):
    require_public(episode)
    return asyncio.run(execute(episode, llm))
