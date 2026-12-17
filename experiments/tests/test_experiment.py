import asyncio,copy,importlib,json
from pathlib import Path
import pytest
from settings import ROOT,MODELS
from prepare_dataset import parse_rows
from protocol import parse,knowledge,MOCK_DECISION,public_episode,CLASS_IDS,ACTION_TO_CLASS,parse_har_v1,parse_har_v2
from domain import ADLState
from llm import LLM,BudgetStop
from run_experiments import select

@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    import requests
    def forbidden(*a,**kw):raise AssertionError('Network forbidden during validation')
    monkeypatch.setattr(requests,'post',forbidden)
    monkeypatch.setattr(requests,'get',forbidden)

@pytest.fixture
def model(tmp_path):return LLM(MODELS['gemini'],tmp_path,mock=True)

def small():return {'events':[{'t':0.,'sensor':'I06','value':'PRESENT'},{'t':2.,'sensor':'I06','value':'ABSENT'},{'t':3.,'sensor':'AD1-C','value':'0.3'}]}

def test_corpus_counts_and_instruction_audit():
    m=json.loads((ROOT/'dataset/manifest.json').read_text());assert (m['participants'],m['episodes'],m['retained_events'],m['excluded_instruction_events'])==(44,220,11578,8)
    assert m['issues']=={'timestamp_regression':0,'exact_duplicate_retained':2,'undocumented_sensor':2}


def test_pilot_balance_and_participant_isolation():
    refs=json.loads((ROOT/'dataset/prepared/references.json').read_text());selection=json.loads((ROOT/'dataset/prepared/selection.json').read_text());eps=select('pilot',None)
    assert len(eps)==20
    assert {(e['activity'],refs[e['id']]['error_condition']) for e in eps}=={(a,c) for a in range(1,6) for c in [False,True]}
    dev={refs[e]['participant'] for e,s in selection['split'].items() if s=='development'};final={refs[e]['participant'] for e,s in selection['split'].items() if s=='final'}
    assert not dev&final and len(dev)==4 and len(final)==40
    assert len(select('final',None))==200


def test_instruction_removed_phone_retained_duplicates_retained():
    csv='date,time,sensor,message\n2008-01-01,10:00:00,E01,START_INSTRUCT\n2008-01-01,10:00:03,asterisk,START\n2008-01-01,10:00:03,asterisk,START\n2008-01-01,10:00:07,asterisk,END\n'
    events,original,removed,issues=parse_rows(csv)
    assert len(events)==3 and len(removed)==1 and events[0]['t']==0 and events[-1]['t']==4
    assert len(issues)==1 and issues[0]['type']=='exact_duplicate_retained'


def test_temporal_sort_stable_not_heuristic_grouping():
    csv='date,time,sensor,message\n2008-01-01,10:00:03,I06,ABSENT\n2008-01-01,10:00:01,M01,ON\n2008-01-01,10:00:01,M02,ON\n'
    ev,_,_,issues=parse_rows(csv);assert [e['sensor'] for e in ev]==['M01','M02','I06'];assert issues[0]['type']=='timestamp_regression'


def test_domain_numeric_stats_without_binary_inference():
    state=ADLState()
    for t,v in enumerate(['0.1','0.5','0.2']):state.observe({'t':t,'sensor':'AD1-A','value':v})
    d=state.snapshot();analog=d['sensors']['AD1-A'];assert analog['numeric']['min']==.1 and analog['numeric']['max']==.5
    assert analog['numeric']['threshold'] is None and analog['last_observed_value']=='0.2'
    assert 'I06' not in d['sensors'] and 'message_counts_by_value' not in analog


def test_analog_mapping_single_and_consistent():
    from knowledge import ANALOG_MAPPING
    doc=knowledge()['sensor_documentation']
    assert ANALOG_MAPPING=={'AD1-A':'stove burner','AD1-B':'hot water','AD1-C':'cold water'}
    for sensor,name in ANALOG_MAPPING.items():assert doc[sensor]['meaning']==name
    assert 'CONFLICT' not in str(knowledge())

@pytest.mark.parametrize('approach,calls',[('naive',1),('contextagent',1),('opencha',3),('openeda',1)])
def test_native_flow_with_mock(approach,calls,model):
    model.begin(approach+'/private-id');result=importlib.import_module('approaches.'+approach).run(small(),model)
    assert result['decision']['action']=='RegisterPhoneCall' and len(result['actions'])==1 and result['actions'][0]['success'] and model.calls==calls
    records=[json.loads(l) for l in (model.directory/'calls.jsonl').read_text().splitlines()]
    text=json.dumps([r['messages'] for r in records if r['event']=='request'])
    assert not any(s in text for s in ['private-id','adl_error','adl_noerror','E01','START_INSTRUCT','p01.t'])
    if approach=='opencha':
        assert [t['task'] for t in model.tasks]==['GetSensorEvents','GetActivityProcedure']
        assert model.tasks[0]['result']==small()['events']
    if approach=='openeda':
        assert result['derived']['message_count']==3
        user=[r for r in records if r['event']=='request'][0]['messages'][1]['content']
        assert 'attributes' in user and '"events"' not in user and 'original_input' not in user


def test_openeda_observes_every_event_once_and_calls_only_at_end(model,monkeypatch):
    from approaches import openeda
    seen=[];original=openeda.ProcessingTask.process
    async def track(self,event):
        seen.append(copy.deepcopy(event.payload));return await original(self,event)
    monkeypatch.setattr(openeda.ProcessingTask,'process',track)
    model.begin('test');openeda.run(small(),model)
    assert len(seen)==4 and seen[-1]=={'end':True} and model.calls==1
    for seen_event,source in zip(seen[:-1],small()['events']):assert seen_event=={'observation':source}


def test_openeda_state_resets_between_episodes(model):
    from approaches.openeda import run
    model.begin('first');run(small(),model)
    second={'events':[{'t':0,'sensor':'asterisk','value':'START'}]}
    model.begin('second');result=run(second,model)
    assert set(result['derived']['sensors'])=={'asterisk'} and result['derived']['message_count']==1


def test_contextagent_preserves_each_observation_and_relative_time():
    from approaches.contextagent import extract
    lines=extract(small()['events']).splitlines();assert len(lines)==3
    for line,event in zip(lines,small()['events']):assert all(str(event[k]) in line for k in ['t','sensor','value'])


def test_native_framework_methods_retained():
    from approaches.opencha import Planner
    from openCHA.planners.tree_of_thought import TreeOfThoughtPlanner
    assert Planner.plan is TreeOfThoughtPlanner.plan
    from approaches.openeda import EndPlanning
    from openeda.layers import PlanningLayer
    assert EndPlanning._build_prompt is PlanningLayer._build_prompt

@pytest.mark.parametrize('code',["import os",'while True: pass',"self.execute_task('GetSensorEvents', [1])","x = open('file')",'self = 4'])
def test_opencha_rejects_unbounded_or_invalid_dispatch(code,model):
    from approaches.opencha import Planner,Bridge
    p=Planner(llm_model=Bridge(audit=model,role='planner'),available_tasks=[])
    with pytest.raises((ValueError,SyntaxError)):p.parse('```python\n'+code+'\n```')


def test_opencha_device_absence_is_unknown_not_negative(model):
    from approaches.opencha import ADLTask,TASKS
    task=ADLTask(name='GetDeviceState',chat_name='State',description=TASKS['GetDeviceState'][1],inputs=TASKS['GetDeviceState'][0],episode=small(),audit=model);task.audit=model
    result=task.execute(['I08']);assert result=={'last_observed':None,'current_physical_state':'unknown'}

@pytest.mark.parametrize('decision',[
 {'classification':'normal','proactive_score':3,'evidence':[],'action':'no_action'},
 {'classification':'indeterminate','proactive_score':0,'evidence':[],'action':'review_insufficient'},
 {'classification':'deviation','proactive_score':4,'evidence':[],'action':'no_action'},
 {'classification':'normal','proactive_score':True,'evidence':[],'action':'no_action'}])
def test_invalid_decision_not_repaired(decision):
    with pytest.raises(ValueError):parse(json.dumps(decision))


def test_evaluator_separates_indeterminate_failure_and_negative():
    from evaluate_results import summarize
    refs={str(i):{'error_condition':True} for i in range(3)}
    rows=[{'id':'0','status':'ok','decision':{'classification':'indeterminate'}},{'id':'1','status':'failure','decision':None},{'id':'2','status':'ok','decision':{'classification':'deviation'}}]
    result=summarize(rows,3,refs,[])
    assert result['binary_coverage']==1/3 and result['indeterminate']==1 and result['failures_or_missing']==1
    assert result['accuracy_binary_only']==1 and result['correct_over_all_expected']==1/3 and result['specificity'] is None


def test_model_budget_applies_to_all_stages(model):
    model.begin('scope')
    for _ in range(3):model.generate([{'role':'system','content':'x'},{'role':'user','content':'y'}])
    with pytest.raises(BudgetStop):model.generate([{'role':'system','content':'x'},{'role':'user','content':'y'}])
    assert model.calls==3


def test_public_boundary_strips_every_reference_field():
    private=dict(small(),activity=3,id='p99.t3',original_id='adl_error/p99.t3.csv',participant='p99',condition='adl_error',sequence_position=3)
    private['events']=copy.deepcopy(private['events']);private['events'][0]['absolute_timestamp']='2008-01-01 12:00:00'
    assert public_episode(private)==small()
    other=dict(private,activity=1,participant='p01',condition='adl_noerror',sequence_position=1)
    assert public_episode(other)==public_episode(private)


def test_pilot_shuffled_reproducibly_and_limit_is_prefix():
    first=select('pilot',None);second=select('pilot',None)
    assert first==second and len(first)==20 and select('pilot',3)==first[:3]
    assert [e['id'] for e in first]!=sorted(e['id'] for e in first)
    assert [e['activity'] for e in first]!=[1,2,3,4,5]*4


@pytest.mark.parametrize('approach',['naive','contextagent','opencha','openeda'])
def test_adapters_reject_private_metadata(approach,model):
    with pytest.raises(ValueError,match='private metadata'):
        importlib.import_module('approaches.'+approach).run(dict(small(),activity=4),model)
    assert model.calls==0


def test_catalog_exposes_all_five_equally_and_has_no_oracle():
    common=knowledge();assert [a['id'] for a in common['activity_candidates']]==list(CLASS_IDS.values())
    assert not {'activity','expected_activity','proactive_score'}&common.keys()
    with pytest.raises(TypeError):knowledge(3)


def test_opencha_catalog_task_does_not_access_reference(model):
    from approaches.opencha import ADLTask,TASKS
    task=ADLTask(name='GetActivityProcedure',chat_name='Catalog',description=TASKS['GetActivityProcedure'][1],inputs=[],episode=small(),audit=model);task.audit=model
    assert task.execute([])==knowledge()


def test_semantic_attributes_are_observations_not_physical_durations():
    state=ADLState()
    for e in small()['events']:state.observe(e)
    d=state.snapshot();med=d['sensors']['I06']
    assert med['message_count']==2 and med['observed_value_changes']==1
    assert med['between_value_run_observations_s']==[2]
    assert d['observation_span_s']==3
    assert not any(k in med for k in ['duration_s','ON_duration','activation_count','ordered_transitions'])
    first=ADLState();first.observe(small()['events'][0]);m=first.snapshot()['sensors']['I06'];assert m['observed_value_changes']==0


@pytest.mark.parametrize('action',list(ACTION_TO_CLASS))
@pytest.mark.parametrize('approach',['naive','contextagent','opencha','openeda'])
def test_selected_action_is_really_recorded(approach,action,model,monkeypatch):
    original=model.fake
    def fake(stage):
        result=original(stage)
        if stage not in ['opencha_strategy','opencha_code']:result['text']=json.dumps({'action':action,'arguments':{},'evidence':['I06 reported ABSENT at t=2 seconds.']})
        return result
    monkeypatch.setattr(model,'fake',fake);model.begin('test')
    r=importlib.import_module('approaches.'+approach).run(small(),model)
    assert r['decision']['action']==action
    assert r['actions'][0]['status']=='executed' and r['actions'][0]['success']
    records=[json.loads(l) for l in (model.directory/'activity_registry.jsonl').read_text().splitlines()]
    assert records==[{'scope':'test','action':action,'activity':ACTION_TO_CLASS[action]}]


def test_har_metrics_multiclass_abstention_failures_and_conditions():
    from evaluate_results import summarize_har
    def decision(c):return {'activity':c,'evidence':['Observed sensor evidence.']}
    refs={str(i):{'activity':c} for i,c in enumerate([1,2,3,4,5])}
    rows=[{'id':'0','status':'ok','decision':decision(CLASS_IDS[1])},
          {'id':'1','status':'ok','decision':decision(CLASS_IDS[1])},
          {'id':'2','status':'ok','decision':decision('indeterminate')},
          {'id':'3','status':'failure','decision':None}]
    g=summarize_har(rows,list(refs),refs,[])
    assert g['expected']==5 and g['valid_responses']==3 and g['classified']==2
    assert g['accuracy_classified_only']==.5 and g['correct_over_all_expected']==.2
    assert g['indeterminate']==1 and g['failures_or_missing']==2 and g['coverage']==.4
    assert g['confusion_matrix']['true_rows_predicted_columns'][1][0]==1
    assert g['precision_macro']==pytest.approx(.1) and g['recall_macro']==pytest.approx(.2) and g['f1_macro']==pytest.approx((2/3)/5)


def test_all_indeterminate_is_not_zero_accuracy_or_false_normal():
    from evaluate_results import summarize_har
    refs={'x':{'activity':1}};g=summarize_har([{'id':'x','status':'ok','decision':{'activity':'indeterminate','evidence':['legacy']}}],['x'],refs,[])
    assert g['accuracy_classified_only'] is None and g['f1_macro'] is None
    assert g['correct_over_all_expected']==0 and g['indeterminate_rate']==1


@pytest.mark.parametrize('raw',[
 '{"activity":"unknown_class","evidence":["x"]}',
 '{"activity":"making_phone_call","evidence":[]}',
 '{"activity":"making_phone_call","evidence":["x"],"proactive_score":5}',
 '{"action":null,"arguments":{},"evidence":["x"]}',
 '{"proactive_score":4,"action":"RegisterCooking","arguments":{},"evidence":["x"]}',
 '{"action":"RegisterCooking","arguments":{},"evidence":["a","b","c"]}',
 '{"action":"RegisterCooking","arguments":{},"evidence":["' + ' '.join(['w']*16) + '"]}',
 '{"action":"RegisterCooking","action":"RegisterPhoneCall","arguments":{},"evidence":["x"]}'])
def test_har_output_is_strict(raw):
    with pytest.raises(ValueError):parse(raw)


def test_historical_deviation_evaluator_dispatch_is_preserved(tmp_path):
    from evaluate_results import evaluate
    from run_experiments import data_hash
    episode=select('pilot',1)[0]
    manifest={'mock':True,'data_hash':data_hash(),'episode_ids':[episode['id']], 'plan':{'approaches':['naive']}}
    (tmp_path/'manifest.json').write_text(json.dumps(manifest))
    row={'id':episode['id'],'approach':'naive','status':'ok','decision':{'classification':'indeterminate','proactive_score':None,'evidence':['legacy'],'action':'review_insufficient'}}
    (tmp_path/'episodes.jsonl').write_text(json.dumps(row)+'\n')
    result=evaluate(tmp_path)
    assert result['groups']['naive']['indeterminate']==1 and 'binary_coverage' in result['groups']['naive']
    assert 'task' not in result


def test_har_interrupted_calls_and_transport_retries_not_lost_in_accounting():
    from evaluate_results import summarize_har
    calls=[{'event':'request','logical_call':7},{'event':'request','logical_call':7},{'event':'request','logical_call':8}]
    g=summarize_har([],['e'],{'e':{'activity':1}},calls)
    assert g['logical_queries']==2 and g['attempts']==3 and g['failures_or_missing']==1

@pytest.mark.parametrize('score,action',[(2,'RegisterCooking'),(3,None),(True,None),(6,'RegisterCooking')])
def test_v2_score_gates_execution_equally(score,action):
    with pytest.raises(ValueError):parse_har_v2(json.dumps({'proactive_score':score,'action':action,'arguments':{},'evidence':['x']}))


@pytest.mark.parametrize('approach',['naive','contextagent','opencha','openeda'])
def test_bad_arguments_preserve_selection_but_block_registration(approach,model,monkeypatch):
    original=model.fake
    def fake(stage):
        r=original(stage)
        if stage not in ['opencha_strategy','opencha_code']:r['text']=json.dumps({'action':'RegisterCooking','arguments':{'activity':'different'},'evidence':['AD1-C observed.']})
        return r
    monkeypatch.setattr(model,'fake',fake);model.begin('badargs')
    r=importlib.import_module('approaches.'+approach).run(small(),model)
    assert r['decision']['action']=='RegisterCooking' and r['status']=='argument_failure'
    assert r['actions'][0]['status']=='invalid_arguments' and not r['actions'][0]['attempted']
    assert not (model.directory/'activity_registry.jsonl').exists()


@pytest.mark.parametrize('approach',['naive','contextagent','opencha','openeda'])
def test_local_write_failure_is_not_har_selection_failure(approach,model,monkeypatch):
    import actions
    original_write=actions.append;original_fake=model.fake
    def failing(path,record):
        if path.name=='activity_registry.jsonl':raise OSError('test local write failure')
        return original_write(path,record)
    def fake(stage):
        r=original_fake(stage)
        if stage not in ['opencha_strategy','opencha_code']:r['text']=json.dumps({'action':'RegisterCooking','arguments':{},'evidence':['AD1-C observed.']})
        return r
    monkeypatch.setattr(actions,'append',failing);monkeypatch.setattr(model,'fake',fake);model.begin('writefail')
    r=importlib.import_module('approaches.'+approach).run(small(),model)
    assert r['status']=='execution_failure' and r['decision']['action']=='RegisterCooking'
    assert r['actions'][0]['attempted'] and not r['actions'][0]['success']
    assert r['actions'][0]['status']=='execution_failed_or_unknown'


def test_openeda_action_execution_occurs_inside_original_action_layer(model,monkeypatch):
    from approaches import openeda
    from openeda.layers import ActionLayer
    from openeda.core import TaskRegistry
    registered=[];active=[];original_register=TaskRegistry.register_action_task;original_layer=ActionLayer.execute;original_task=openeda.LocalAction.execute;original_fake=model.fake
    def register(self,task):registered.append(task.name);return original_register(self,task)
    async def layer(self,requests):
        active.append(True)
        try:return await original_layer(self,requests)
        finally:active.pop()
    async def action(self,params):
        assert active
        return await original_task(self,params)
    def fake(stage):
        r=original_fake(stage);r['text']=json.dumps({'action':'RegisterHandWashing','arguments':{},'evidence':['AD1-C observed.']});return r
    monkeypatch.setattr(TaskRegistry,'register_action_task',register);monkeypatch.setattr(ActionLayer,'execute',layer);monkeypatch.setattr(openeda.LocalAction,'execute',action);monkeypatch.setattr(model,'fake',fake)
    model.begin('native-layer');result=openeda.run(small(),model)
    assert set(registered)==set(ACTION_TO_CLASS) and len(registered)==5
    assert result['actions'][0]['record']['activity']=='washing_hands'


def test_opencha_final_action_uses_native_dispatch_after_response_generator(model,monkeypatch):
    from approaches import opencha
    original_dispatch=opencha.Orchestrator.execute_task;original_fake=model.fake;seen=[];final=[]
    def dispatch(self,name,inputs):
        if name in ACTION_TO_CLASS:assert final;seen.append(name)
        return original_dispatch(self,name,inputs)
    def fake(stage):
        r=original_fake(stage)
        if stage=='opencha_final':
            final.append(True);r['text']=json.dumps({'action':'RegisterCleaning','arguments':{},'evidence':['AD1-C observed.']})
        return r
    monkeypatch.setattr(opencha.Orchestrator,'execute_task',dispatch);monkeypatch.setattr(model,'fake',fake);model.begin('native-dispatch')
    r=opencha.run(small(),model);assert seen==['RegisterCleaning'] and r['actions'][0]['success'] and model.calls==3


def test_action_selection_accuracy_survives_bad_arguments_and_failed_execution():
    from evaluate_results import summarize_har
    def d(action,args):return {'action':action,'arguments':args,'evidence':['sensor evidence']}
    rows=[{'id':'1','status':'argument_failure','decision':d('RegisterCooking',{'x':1}),'actions':[{'action':'RegisterCooking','status':'invalid_arguments','attempted':False,'success':False}]},
          {'id':'2','status':'execution_failure','decision':d('RegisterHandWashing',{}),'actions':[{'action':'RegisterHandWashing','status':'execution_failed_or_unknown','attempted':True,'success':False}]}]
    refs={'1':{'activity':3},'2':{'activity':2}}
    g=summarize_har(rows,list(refs),refs,[],action_mode=True)
    assert g['accuracy_classified_only']==1 and g['correct_over_all_expected']==1
    e=g['action_execution'];assert e['arguments_invalid']==1 and e['arguments_valid']==1
    assert e['technical_attempts']==1 and e['technical_successes']==0 and e['selected_without_successful_execution']==2


def test_har_v1_parser_is_preserved():
    d={'activity':'preparing_food','evidence':['legacy evidence']}
    assert parse_har_v1(json.dumps(d))==d
    with pytest.raises(ValueError):parse(json.dumps(d))


def test_successful_execution_does_not_imply_correct_selection():
    from evaluate_results import summarize_har
    row={'id':'x','status':'ok','decision':{'action':'RegisterCooking','arguments':{},'evidence':['sensor evidence']},
         'actions':[{'action':'RegisterCooking','status':'executed','attempted':True,'success':True}]}
    g=summarize_har([row],['x'],{'x':{'activity':5}},[],action_mode=True)
    assert g['accuracy_classified_only']==0 and g['action_execution']['technical_successes']==1


def test_diagnostic_set_has_five_balanced_reproducible_dev_episodes():
    first=select('diagnostic',None);second=select('diagnostic',None)
    selection=json.loads((ROOT/'dataset/prepared/selection.json').read_text())
    assert first==second and len(first)==5
    assert sorted(e['activity'] for e in first)==[1,2,3,4,5]
    assert all(selection['split'][e['id']]=='development' for e in first)


def test_openeda_decision_attributes_preserve_timeline_and_semantics():
    state=ADLState()
    events=[
        {'t':0.0,'sensor':'M17','value':'ON'},{'t':1.0,'sensor':'M17','value':'OFF'},
        {'t':2.0,'sensor':'M17','value':'ON'},{'t':3.0,'sensor':'AD1-B','value':'0.05'},
        {'t':4.0,'sensor':'AD1-B','value':'0.30'},{'t':5.0,'sensor':'AD1-B','value':'0.20'},
        {'t':6.0,'sensor':'D01','value':'OPEN'},{'t':7.0,'sensor':'I06','value':'ABSENT'},
        {'t':8.0,'sensor':'D01','value':'CLOSE'},{'t':9.0,'sensor':'M13','value':'ON'},
    ]
    for e in events:state.observe(e)
    attrs=state.decision_attributes()
    assert attrs['observed_sensor_groups']=={'phone':[],'items':['I06'],'cabinet':['D01'],'analog':['AD1-B'],'motion':['M17','M13']}
    assert attrs['motion_trajectory']==[{'sensor':'M17','on_count':2,'t':[0.0,2.0]},{'sensor':'M13','on_count':1,'t':[9.0,9.0]}]
    assert [x['sensor'] for x in attrs['key_timeline']]==[
        'AD1-B (hot water)','AD1-B (hot water)','AD1-B (hot water)',
        'D01 (kitchen cabinet door)','I06 (medication container)','D01 (kitchen cabinet door)'
    ]
    assert attrs['non_motion_sensors']['AD1-B (hot water)']['numeric']['threshold'] is None
    assert not any(k in json.dumps(attrs) for k in ['ON_duration','activation_count','washing_hands','preparing_food','eating_and_medication'])
