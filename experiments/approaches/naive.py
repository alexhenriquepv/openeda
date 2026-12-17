from actions import execute_selected,pipeline_status
import json
from protocol import SYSTEM, knowledge, parse, require_public

def run(episode,llm):
    require_public(episode)
    content=dict(knowledge(),events=episode['events'])
    prediction=parse(llm.generate([{'role':'system','content':SYSTEM},{'role':'user','content':json.dumps(content,ensure_ascii=False,separators=(',',':'))}]))
    actions=execute_selected(prediction,llm)
    return {'decision':prediction,'actions':actions,'status':pipeline_status(actions),'derived':{},'processing_s':0.}
