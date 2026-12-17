"""Actual local registration backend shared by domain action implementations.

Only an architecture's action/tool execution path calls this backend. The
experimental runner neither selects an action nor executes registrations.
"""
from protocol import ACTION_TO_CLASS
from llm import append

def argument_validation(name,parameters):
    valid=name in ACTION_TO_CLASS and isinstance(parameters,dict) and not parameters
    return {'valid':valid,'unexpected_keys':sorted(parameters) if isinstance(parameters,dict) else [],'expected':'No arguments; episode context is supplied by the architecture, not by the model.'}

def execute_registration(name,parameters,llm,log):
    check=argument_validation(name,parameters)
    entry={'action':name,'arguments':parameters,'argument_validation':check,'attempted':False,'success':False,'external_execution':False}
    if not check['valid']:
        entry['status']='invalid_arguments'
    else:
        entry['attempted']=True
        record={'scope':llm.scope,'action':name,'activity':ACTION_TO_CLASS[name]}
        try:
            append(llm.directory/'activity_registry.jsonl',record)
            entry.update(status='executed',success=True,record=record)
        except OSError as error:
            entry.update(status='execution_failed_or_unknown',error_type=type(error).__name__)
    log.append(entry)
    append(llm.directory/'actions.jsonl',dict(entry,scope=llm.scope))
    return entry

def execute_selected(decision,llm):
    log=[]
    if decision['action'] is not None:execute_registration(decision['action'],decision['arguments'],llm,log)
    return log

def pipeline_status(log):
    if any(e['status']=='invalid_arguments' for e in log):return 'argument_failure'
    if any(not e['success'] for e in log):return 'execution_failure'
    return 'ok'
