"""Native ToT/Orchestrator/ResponseGenerator with real ADL retrieval Tasks."""
import ast,json,re,sys,textwrap,time
from typing import Any,List
from settings import REPOSITORY,STRATEGY_TOKENS,CODE_TOKENS,MAX_TASKS_PER_EPISODE
sys.path.insert(0,str(REPOSITORY/'opencha/src'))
from openCHA.llms import BaseLLM
from openCHA.tasks import BaseTask
from openCHA.planners.tree_of_thought import TreeOfThoughtPlanner
from openCHA.orchestrator.orchestrator import Orchestrator
from openCHA.datapipes.memory import Memory
from openCHA.response_generators.response_generator import BaseResponseGenerator
from protocol import SYSTEM,knowledge,parse,require_public,ACTION_TO_CLASS
from actions import execute_registration,pipeline_status
from domain import ADLState

class Bridge(BaseLLM):
    audit:Any
    role:str
    count:int=0
    def _prepare_prompt(self,prompt):return prompt
    def _parse_response(self,response):return response
    def generate(self,query,**kwargs):
        self.count+=1;stage=('opencha_strategy' if self.count==1 else 'opencha_code') if self.role=='planner' else 'opencha_final'
        cap=(STRATEGY_TOKENS if self.count==1 else CODE_TOKENS) if self.role=='planner' else None
        instruction=SYSTEM
        if self.role=='planner':
            instruction=('Recognize the activity in a completed episode using the five candidates and real retrieved sensor data; do not assess procedure compliance. '
                         'Missing readings do not prove absence of use. Analog levels are not calibrated ON/OFF states. '
                         'Intermediate output follows the native planner format. Use retrieval Tasks only here; the Response Generator issues the final registration request. Do not register before that decision. '
                         'Use self.execute_task with ordered positional lists. No imports or loops.')
        return self.audit.generate([{'role':'system','content':instruction},{'role':'user','content':query}],stage=stage,cap=cap)

TASKS={
 'GetSensorEvents':([], 'Return ALL chronological normalized events of the completed episode. No condition or identity metadata.'),
 'GetActivityProcedure':([], 'Return the complete public catalog of all five candidate activities, sensor documentation and observation limitations; never select using a reference label.'),
 'GetDeviceState':(['Exact sensor ID'], 'Return the last observed reading and time; not necessarily the physical state at episode end.'),
 'GetObjectHistory':(['Exact sensor ID'], 'Return all original chronological observations for one sensor, including timestamps.'),
 'GetActivityStatistics':([], 'Compute domain statistics, transitions and numeric analog summaries from the observed events without classifying the episode.')}

class ADLTask(BaseTask):
    episode:Any
    audit:Any
    dependencies:List[str]=[]
    outputs:List[str]=['Actual structured evidence from the current episode; never simulated.']
    output_type:bool=False
    def _execute(self,inputs):
        if len(self.audit.tasks)>=MAX_TASKS_PER_EPISODE:raise RuntimeError('Task invocation ceiling exceeded')
        expected=len(TASKS[self.name][0])
        if len(inputs)!=expected:raise ValueError('Wrong Task arity')
        start=time.perf_counter();events=self.episode['events']
        if self.name=='GetSensorEvents':result=events
        elif self.name=='GetActivityProcedure':result=knowledge()
        elif self.name=='GetObjectHistory':result=[e for e in events if e['sensor']==inputs[0]]
        elif self.name=='GetDeviceState':
            found=[e for e in events if e['sensor']==inputs[0]]
            result={'last_observed':found[-1] if found else None,'current_physical_state':'unknown'}
        else:
            state=ADLState()
            for e in events:state.observe(e)
            result=state.snapshot()
        self.audit.tasks.append({'task':self.name,'inputs':inputs,'result':result,'processing_s':time.perf_counter()-start})
        return result

class RegistrationTask(BaseTask):
    audit:Any
    execution_log:Any
    requested_arguments:Any=None
    inputs:List[str]=[]
    outputs:List[str]=['Actual local write outcome, with separate argument validation and success.']
    output_type:bool=False
    def _execute(self,inputs):
        return execute_registration(self.name,self.requested_arguments,self.audit,self.execution_log)

class Planner(TreeOfThoughtPlanner):
    @property
    def _planner_prompt(self):
        prompts=super()._planner_prompt
        prompts=[p.replace('health assistant','episodic HAR assistant').replace('health-related queries','activity recognition queries').replace('health and well-being','most compatible activity class') for p in prompts]
        prompts[0]+='\nCompare three concise evidence-retrieval strategies, pros and cons, then Decision:. Target 300 words. Stop the strategy at evidence retrieval. Registration is requested later by the Response Generator under the shared score policy.'
        prompts[1]+='\nUse only the listed retrieval Tasks in this code block. Do not call Register actions here; the final response will request at most one registration after evidence retrieval.'
        return prompts
    def parse(self,query,**kwargs):
        blocks=re.findall(r'^\s*```(?:python)?[^\n]*\n(.*?)^\s*```\s*$',query,re.M|re.S)
        if len(blocks)!=1:raise ValueError('Expected one complete Python block')
        code=blocks[0]
        try:tree=ast.parse(code)
        except IndentationError:
            wrapped=ast.parse('if True:\n'+code)
            code=textwrap.dedent(code);tree=ast.parse(code)
            expected=ast.Module(body=wrapped.body[0].body,type_ignores=[])
            if ast.dump(tree,include_attributes=False)!=ast.dump(expected,include_attributes=False):raise ValueError('Indentation normalization changes literal values')
        if len(list(ast.walk(tree)))>1000:raise ValueError('Plan too large')
        # Support conditionals and local evidence operations; bound all real Tasks.
        allowed=(ast.Module,ast.Assign,ast.Expr,ast.If,ast.Pass,ast.Name,ast.Load,ast.Store,ast.Constant,ast.List,ast.Tuple,ast.Dict,ast.Subscript,ast.Slice,ast.Call,ast.Attribute,ast.Compare,ast.Eq,ast.NotEq,ast.Gt,ast.GtE,ast.Lt,ast.LtE,ast.Is,ast.IsNot,ast.In,ast.NotIn,ast.BoolOp,ast.And,ast.Or,ast.UnaryOp,ast.Not,ast.USub,ast.BinOp,ast.Add,ast.JoinedStr,ast.FormattedValue,ast.keyword)
        for node in ast.walk(tree):
            if not isinstance(node,allowed):raise ValueError('Unsafe or unbounded plan construct: '+type(node).__name__)
            if isinstance(node,ast.Name) and (node.id.startswith('__') or node.id in ['open','eval','exec','globals','locals']):raise ValueError('Unsafe name')
            if isinstance(node,ast.Attribute) and node.attr not in ['execute_task','get']:raise ValueError('Unsafe attribute')
            if isinstance(node,ast.Call):
                if not isinstance(node.func,ast.Attribute) or node.func.attr not in ['execute_task','get']:raise ValueError('Only Task calls and metadata get are allowed')
                if node.func.attr=='execute_task':
                    if not isinstance(node.func.value,ast.Name) or node.func.value.id!='self' or len(node.args)!=2 or node.keywords:raise ValueError('Invalid dispatch')
                    if not isinstance(node.args[0],ast.Constant) or node.args[0].value not in TASKS:raise ValueError('Unknown Task')
                    if not isinstance(node.args[1],(ast.List,ast.Tuple)) or len(node.args[1].elts)!=len(TASKS[node.args[0].value][0]):raise ValueError('Invalid positional arity')
            if isinstance(node,ast.Assign) and any(not isinstance(t,ast.Name) or t.id in ['self','event_payload','execute_task'] for t in node.targets):raise ValueError('Invalid assignment')
        return code

class Response(BaseResponseGenerator):
    @property
    def _generator_prompt(self):return 'Public activity documentation:\n{query}\nActual retrieved Task results:\n{thinker}\nSelect and request the single best-supported registration action from the catalog; return the common JSON contract. Do not require every procedural step to be observed.'

def run(episode,llm):
    require_public(episode)
    tasks={}
    for name,(inputs,description) in TASKS.items():
        t=ADLTask(name=name,chat_name=name,description=description,inputs=inputs,episode=episode,audit=llm);t.audit=llm;tasks[name]=t
    retrieval_tasks=list(tasks.values())
    execution_log=[]
    for name in ACTION_TO_CLASS:
        task=RegistrationTask(name=name,chat_name=name,description='Register '+ACTION_TO_CLASS[name]+' locally; no model arguments.',audit=llm,execution_log=None)
        task.audit=llm;task.execution_log=execution_log;tasks[name]=task
    planner=Planner(llm_model=Bridge(audit=llm,role='planner'),available_tasks=retrieval_tasks,summarize_prompt=False,compact_planning=False,direct_single_task=False)
    response=Response(llm_model=Bridge(audit=llm,role='final'),summarize_prompt=False,compact_response=False,structured_decision=False)
    engine=Orchestrator(planner=planner,datapipe=Memory(data={}),response_generator=response,available_tasks=tasks,max_retries=0,max_final_answer_execute_retries=1,previous_actions=[],current_actions=[],runtime={})
    raw=engine.run(query=json.dumps(knowledge(),ensure_ascii=False,separators=(',',':')),strict_execution=True)
    decision=parse(raw)
    if decision['action'] is not None:
        tasks[decision['action']].requested_arguments=decision['arguments']
        engine.execute_task(decision['action'],[])
    return {'decision':decision,'actions':execution_log,'status':pipeline_status(execution_log),'derived':{},'tasks':llm.tasks,'processing_s':sum(t['processing_s'] for t in llm.tasks)}
