from actions import execute_selected,pipeline_status
"""Original ICL prompt/context pattern, CASAS deterministic sensory extraction; no personas."""
import json,time
from settings import REPOSITORY
from knowledge import SENSORS,ITEMS
from protocol import SYSTEM,knowledge,parse,require_public

def extract(events):
    # One sentence per observation; no grouping or temporal reordering.
    lines=[]
    for e in events:
        sensor=e['sensor']
        meaning=ITEMS.get(sensor, 'PIR motion' if sensor.startswith('M') else {'D01':'cabinet door','asterisk':'phone use'}.get(sensor,'analog level; identity per documentation' if sensor.startswith('AD') else 'undocumented object'))
        lines.append(f"At t={e['t']} seconds, {sensor} ({meaning}) reported {e['value']}.")
    return '\n'.join(lines)

def run(episode,llm):
    require_public(episode)
    start=time.perf_counter();sensory=extract(episode['events'])
    prefix=(REPOSITORY/'ContextAgent/prompt/baselines/icl_zs.txt').read_text().split('## Tool set:')[0]
    prefix=prefix.split('When generating the response,',1)[0]
    prefix=prefix.replace("multi-modal sensors on the user's wearable devices, such as smart glasses and earphone","ambient sensors in a smart apartment").replace('whether to initiate a proactive service for the user or not','which candidate activity is most compatible with the observations')
    prefix=prefix.replace('Only propose assistance when you fully understand the user\'s actions.','Identify the activity supported by observations; do not require complete procedure compliance.')
    adapted=(prefix+'\nCASAS HAR adaptation: identify a completed activity from the common candidate catalog, not general assistance or procedure compliance. No persona information is supplied. '
             'Select exactly one action from the common registration-tool catalog; do not use Proactive Score gating or abstain.\n'+SYSTEM)
    content='Sensory Context:\n'+sensory+'\nAll five candidate activities and public sensor documentation:\n'+json.dumps(knowledge(),ensure_ascii=False,separators=(',',':'))
    processing=time.perf_counter()-start
    decision=parse(llm.generate([{'role':'system','content':adapted},{'role':'user','content':content}],stage='contextagent_icl'))
    actions=execute_selected(decision,llm)
    return {'decision':decision,'actions':actions,'status':pipeline_status(actions),'derived':{'sensory_context':sensory},'processing_s':processing}
