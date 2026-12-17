"""OpenEDA-CEP: native CEPRule/CEPEngine over unchanged ADLState and PlanningLayer."""
import asyncio, contextlib, sys, time
from settings import REPOSITORY
sys.path.insert(0, str(REPOSITORY))
from openeda.core import EventBus, TaskRegistry
from openeda.layers import OpenEDAEngine
from openeda.models import ActionRequest, Event, TaskResult
from protocol import ACTION_TO_CLASS, SYSTEM, knowledge, parse, require_public
from actions import execute_registration, pipeline_status
from domain import ADLState

# Formalized non-motion sensor modalities derived strictly from knowledge.SENSORS.
# Motion sensors (M01-M26) are excluded from the non-motion modality count.
NON_MOTION_MODALITIES = {
    'phone': lambda s: s == 'asterisk',
    'cabinet': lambda s: s == 'D01',
    'items': lambda s: s.startswith('I'),
    'analog': lambda s: s.startswith('AD'),
}

# Experimental thresholds chosen a priori from development episode lengths/structures (14-164 events):
PERIODIC_INTERVAL = 25
CEP_MIN_WINDOW = 15
CEP_MIN_MODALITIES = 2


def non_motion_modality(sensor):
    for name, pred in NON_MOTION_MODALITIES.items():
        if pred(sensor):
            return name
    return None


class PeriodicCEPRule:
    """Trigger every `interval` events and at episode end if un-evaluated observations exist."""

    def __init__(self, interval=PERIODIC_INTERVAL):
        self.interval = interval
        self.last_reason = None

    def evaluate(self, events):
        if not events:
            self.last_reason = None
            return False
        if events[-1].payload.get('end'):
            if len(events) > 1:
                self.last_reason = 'episode_end'
                return True
            self.last_reason = None
            return False
        if len(events) >= self.interval:
            self.last_reason = f'periodic_{self.interval}'
            return True
        self.last_reason = None
        return False


class ADLEvidenceCEPRule:
    """Simplified causal CEP rule over buffered events (implements openeda.interfaces.CEPRule)."""

    def __init__(self, min_window=CEP_MIN_WINDOW, min_modalities=CEP_MIN_MODALITIES):
        self.min_window = min_window
        self.min_modalities = min_modalities
        self.last_reason = None

    def evaluate(self, events):
        if not events:
            self.last_reason = None
            return False
        if events[-1].payload.get('end'):
            if len(events) > 1:
                self.last_reason = 'episode_end'
                return True
            self.last_reason = None
            return False

        # Condition 2: Phone START followed by END in window.
        seen_phone_start = False
        for ev in events:
            obs = ev.payload.get('observation', {})
            if obs.get('sensor') == 'asterisk':
                if obs.get('value') == 'START':
                    seen_phone_start = True
                elif seen_phone_start and obs.get('value') == 'END':
                    self.last_reason = 'phone_start_end'
                    return True

        # Condition 3: Cabinet OPEN -> at least one item observation -> Cabinet CLOSE in window.
        cabinet_open = False
        saw_item = False
        for ev in events:
            obs = ev.payload.get('observation', {})
            s, v = obs.get('sensor', ''), obs.get('value', '')
            if s == 'D01' and v == 'OPEN':
                cabinet_open = True
                saw_item = False
            elif cabinet_open and s.startswith('I'):
                saw_item = True
            elif cabinet_open and saw_item and s == 'D01' and v == 'CLOSE':
                self.last_reason = 'cabinet_item_cycle'
                return True

        # Condition 4: At least min_window events and >= min_modalities distinct non-motion modalities.
        if len(events) >= self.min_window:
            modalities = {
                non_motion_modality(ev.payload['observation']['sensor'])
                for ev in events
                if 'observation' in ev.payload
            } - {None}
            if len(modalities) >= self.min_modalities:
                self.last_reason = f'window_{self.min_window}_{self.min_modalities}modalities'
                return True

        self.last_reason = None
        return False


class DeferredAction:
    """ActionTask executing local registration only at episode end (single write per episode)."""

    description = 'Register a fixed activity locally at episode end; no external intervention.'
    parameters_schema = {'type': 'object', 'properties': {}, 'additionalProperties': False}

    def __init__(self, name, llm, log, ended_flag):
        self.name = name
        self.llm = llm
        self.log = log
        self.ended_flag = ended_flag

    async def execute(self, params):
        if not self.ended_flag[0]:
            return {'status': 'deferred_intermediate', 'action': self.name}
        if self.log:
            raise RuntimeError('Duplicate local registration attempted')
        return execute_registration(self.name, params, self.llm, self.log)


# Documented window/rule bounds (no unmotivated parameters added).
PROCESSING_LAYER_MAX_BUFFER = 2048

CEP_RULE_LIMITS = {
    'nocep': {
        'cep_rule': None,
        'window_min_events': 1,
        'window_max_events': 1,
        'description': 'Native CEPEngine.evaluate(..., rule=None) triggers immediately on every received event.',
    },
    'cep': {
        'cep_rule': 'ADLEvidenceCEPRule',
        'processing_layer_buffer_max_events': PROCESSING_LAYER_MAX_BUFFER,
        'rules': {
            'episode_end': {'window_min_events': 2, 'note': 'Requires >=1 un-evaluated observation before end marker; suppresses duplicate when len(window)==1.'},
            'phone_start_end': {'window_min_events': 2, 'window_max_events': PROCESSING_LAYER_MAX_BUFFER},
            'cabinet_item_cycle': {'window_min_events': 3, 'window_max_events': PROCESSING_LAYER_MAX_BUFFER},
            'window_15_2modalities': {'window_min_events': CEP_MIN_WINDOW, 'min_non_motion_modalities': CEP_MIN_MODALITIES, 'window_max_events': PROCESSING_LAYER_MAX_BUFFER},
        },
    },
}


class CEPProcessingTask:
    """ProcessingTask exposing accumulated ADLState attributes on every triggered step."""

    def __init__(self, cep_rule):
        self.state = ADLState()
        self.cep_rule = cep_rule
        self.processing_s = 0.0
        self.sensory_processed = 0
        self.end_markers_processed = 0

    def rule_limits(self):
        return CEP_RULE_LIMITS['nocep'] if self.cep_rule is None else CEP_RULE_LIMITS['cep']

    async def process(self, event):
        start = time.perf_counter()
        ended = bool(event.payload.get('end'))
        if ended:
            self.end_markers_processed += 1
        else:
            self.sensory_processed += 1
            self.state.observe(event.payload['observation'])
        doc = dict(knowledge(), episode_ended=ended)
        features = {'episode_ended': ended, 'attributes': self.state.decision_attributes(), 'documentation': doc}
        self.processing_s += time.perf_counter() - start
        return TaskResult(features=features)


class CEPProvider:
    """Records each triggered decision without exposing prior decisions to the LLM."""

    def __init__(self, llm, rule, tracker, stage_prefix):
        self.llm = llm
        self.rule = rule
        self.tracker = tracker
        self.stage_prefix = stage_prefix
        self.intermediate_decisions = []

    async def decide(self, context, available_tools):
        if {t.name for t in available_tools} != set(ACTION_TO_CLASS):
            raise ValueError('Unexpected action registry')
        idx = self.tracker['index']
        n_total = self.tracker['total']
        ended = bool(self.tracker['ended'])
        all_obs_seen = idx == n_total - 1
        complete_state = ended or (self.rule is not None and all_obs_seen)
        event_kind = 'end_marker' if ended else 'sensory'
        reason = 'no_cep_every_event' if self.rule is None else self.rule.last_reason
        stage = f"{self.stage_prefix}_{'final' if complete_state else 'step'}"
        prev_resps = len(self.llm.responses)
        decision = None
        status = 'ok'
        error_type = None
        error = None
        try:
            raw = self.llm.generate(
                [{'role': 'system', 'content': SYSTEM}, {'role': 'user', 'content': context}],
                stage=stage,
            )
            decision = parse(raw)
        except Exception as exc:
            # Invalid/truncated LLM responses are logged without aborting remaining stream events.
            status = 'invalid_response'
            error_type = type(exc).__name__
            error = str(exc)
        last_resp = self.llm.responses[-1] if len(self.llm.responses) > prev_resps else {}
        usage = last_resp.get('usage', {})
        entry = {
            'step': len(self.intermediate_decisions) + 1,
            'event_kind': event_kind,
            'event_index': idx,
            'events_observed': idx + 1,
            't': self.tracker['t'],
            'reason': reason,
            'window_events': self.tracker['window_events'],
            'window_sensory_events': self.tracker['window_sensory_events'],
            'context_chars': len(context),
            'context_bytes': len(context.encode('utf-8')),
            'all_observations_seen': all_obs_seen,
            'episode_ended': ended,
            'complete_state': complete_state,
            'status': status,
            'decision': decision,
            'input_tokens': usage.get('input_tokens', 0),
            'output_tokens': usage.get('output_tokens', 0),
            'inference_s': last_resp.get('elapsed_s', 0.0),
        }
        if error is not None:
            entry['error_type'] = error_type
            entry['error'] = error
        self.intermediate_decisions.append(entry)
        if status != 'ok':
            return []
        return [
            ActionRequest(
                tool_name=decision['action'],
                parameters=decision['arguments'],
                reasoning=f'Trigger ({reason})',
            )
        ]


async def execute_with_cep(episode, llm, rule, stage_prefix):
    bus = EventBus()
    registry = TaskRegistry()
    task = CEPProcessingTask(rule)
    actions = []
    ended_flag = [False]
    events = episode['events']
    tracker = {'index': 0, 't': events[0]['t'], 'total': len(events), 'ended': False, 'window_events': 0, 'window_sensory_events': 0}
    suppressed = {'sensory': 0, 'end_marker': 0}
    provider = CEPProvider(llm, rule, tracker, stage_prefix)

    registry.register_processing_task('adl', task)
    for name in ACTION_TO_CLASS:
        registry.register_action_task(DeferredAction(name, llm, actions, ended_flag))

    engine = OpenEDAEngine(bus, registry, provider)
    completion = asyncio.Queue()

    orig_process = engine.processing_layer.process
    orig_plan = engine.planning_layer.plan
    orig_execute = engine.action_layer.execute

    async def wrapped_process(event):
        try:
            is_end = bool(event.payload.get('end'))
            buf_events = sum(len(v) for v in engine.processing_layer.task_buffers.values())
            buf_sensory = sum(
                1 for v in engine.processing_layer.task_buffers.values() for ev in v if not ev.payload.get('end')
            )
            tracker['window_events'] = min(buf_events + 1, PROCESSING_LAYER_MAX_BUFFER)
            tracker['window_sensory_events'] = min(buf_sensory + (0 if is_end else 1), PROCESSING_LAYER_MAX_BUFFER)
            res = await orig_process(event)
            if res is None:
                suppressed['end_marker' if is_end else 'sensory'] += 1
                await completion.put(None)
            return res
        except BaseException as error:
            await completion.put(error)
            raise

    async def wrapped_plan(result, event):
        try:
            return await orig_plan(result, event)
        except BaseException as error:
            await completion.put(error)
            raise

    async def wrapped_execute(requests):
        try:
            res = await orig_execute(requests)
            await completion.put(None)
            return res
        except BaseException as error:
            await completion.put(error)
            raise

    engine.processing_layer.process = wrapped_process
    engine.planning_layer.plan = wrapped_plan
    engine.action_layer.execute = wrapped_execute

    worker = asyncio.create_task(engine.start())
    try:
        for i, observation in enumerate(events):
            tracker['index'] = i
            tracker['t'] = observation['t']
            await engine.event_layer.ingest(
                Event(task_name='adl', source={'dataset': 'CASAS'}, payload={'observation': observation})
            )
            status = await completion.get()
            if status is not None:
                raise status

        ended_flag[0] = True
        tracker['ended'] = True
        tracker['index'] = len(events) - 1
        tracker['t'] = events[-1]['t']
        await engine.event_layer.ingest(Event(task_name='adl', source={'dataset': 'CASAS'}, payload={'end': True}))
        status = await completion.get()
        if status is not None:
            raise status

        decs = provider.intermediate_decisions
        if not decs:
            raise RuntimeError('No inference opportunities triggered')
        last_step = decs[-1]
        if not last_step['complete_state']:
            raise RuntimeError('Final triggered step does not cover complete episode state')

        final_decision = last_step['decision'] if last_step['status'] == 'ok' else None
        ep_status = 'ok'
        extra_error = {}
        if final_decision is None:
            # Never mask an invalid complete-state response with a prior intermediate decision.
            ep_status = 'failure'
            extra_error = {
                'error_type': last_step.get('error_type') or 'InvalidResponse',
                'error': last_step.get('error') or 'Invalid final decision',
            }
        elif not actions:
            # Complete state was evaluated on the final sensory observation; execute local write once at end.
            await orig_execute(
                [
                    ActionRequest(
                        tool_name=final_decision['action'],
                        parameters=final_decision['arguments'],
                        reasoning='Single end registration for complete-state decision',
                    )
                ]
            )
            ep_status = pipeline_status(actions)
        else:
            ep_status = pipeline_status(actions)

        sensory_trig = sum(1 for d in decs if d['event_kind'] == 'sensory')
        end_trig = sum(1 for d in decs if d['event_kind'] == 'end_marker')
        stream_stats = {
            'sensory_events_received': len(events),
            'end_markers_received': 1,
            'total_events_received': len(events) + 1,
            'sensory_events_processed': task.sensory_processed,
            'end_markers_processed': task.end_markers_processed,
            'total_events_processed': task.sensory_processed + task.end_markers_processed,
            'sensory_inference_opportunities': len(events),
            'end_marker_inference_opportunities': 1,
            'total_inference_opportunities': len(events) + 1,
            'sensory_inferences_triggered': sensory_trig,
            'end_marker_inferences_triggered': end_trig,
            'total_inferences_triggered': len(decs),
            'sensory_inferences_suppressed': suppressed['sensory'],
            'end_marker_inferences_suppressed': suppressed['end_marker'],
            'total_inferences_suppressed': suppressed['sensory'] + suppressed['end_marker'],
            'invalid_responses': sum(1 for d in decs if d['status'] != 'ok'),
            'window_rule_limits': task.rule_limits(),
        }
        out = {
            'decision': final_decision,
            'derived': task.state.snapshot(),
            'processing_s': task.processing_s,
            'actions': actions,
            'status': ep_status,
            'intermediate_decisions': decs,
            'stream_stats': stream_stats,
            'cep_triggers': [
                {
                    k: v
                    for k, v in d.items()
                    if k in ('step', 'event_kind', 'event_index', 'events_observed', 't', 'reason', 'window_events', 'window_sensory_events', 'context_chars', 'context_bytes', 'complete_state', 'status')
                }
                for d in decs
            ],
        }
        out.update(extra_error)
        return out
    finally:
        worker.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await worker


def count_rule_triggers(events, rule):
    """Offline trigger simulator matching openeda.layers.ProcessingLayer buffering."""
    window = []
    triggers = []
    for i, obs in enumerate(events):
        ev = Event(task_name='adl', source={'dataset': 'CASAS'}, payload={'observation': obs})
        window.append(ev)
        if rule.evaluate(window):
            triggers.append({'event_index': i, 'events_observed': i + 1, 't': obs['t'], 'reason': rule.last_reason})
            window.clear()
    end_ev = Event(task_name='adl', source={'dataset': 'CASAS'}, payload={'end': True})
    window.append(end_ev)
    if rule.evaluate(window):
        triggers.append(
            {
                'event_index': len(events) - 1,
                'events_observed': len(events),
                't': events[-1]['t'],
                'reason': rule.last_reason,
            }
        )
    return triggers


def run(episode, llm):
    require_public(episode)
    return asyncio.run(execute_with_cep(episode, llm, ADLEvidenceCEPRule(), stage_prefix='openeda_cep'))
