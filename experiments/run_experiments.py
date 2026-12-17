#!/usr/bin/env python3
"""Manual experiments; mock mode and dry run never contact providers."""
import argparse,contextlib,hashlib,importlib,importlib.metadata,json,os,platform,random,sys,time,uuid
from datetime import datetime,timezone
from pathlib import Path
from settings import ROOT,REPOSITORY,MODELS,STRATEGY_TOKENS,CODE_TOKENS,MAX_USD,MAX_ATTEMPTS,MAX_TOKENS,SEED
from llm import LLM,append,BudgetStop
from protocol import TASK_VERSION,public_episode

def fingerprint():
    files=[p for p in ROOT.rglob('*.py') if not any(v in p.relative_to(ROOT).parts for v in ['.venv','results','__pycache__'])]
    return hashlib.sha256(b''.join(str(p.relative_to(ROOT)).encode()+p.read_bytes() for p in sorted(files))).hexdigest()

def data_hash():
    base=ROOT/'dataset/prepared'
    return hashlib.sha256(b''.join((base/name).read_bytes() for name in ['episodes.json','references.json','selection.json'])).hexdigest()

def sources():
    result={}
    for name,folder in [('openeda',REPOSITORY/'openeda'),('opencha',REPOSITORY/'opencha/src/openCHA'),('ContextAgent',REPOSITORY/'ContextAgent/src/icl')]:
        result[name]={str(p.relative_to(REPOSITORY)):hashlib.sha256(p.read_bytes()).hexdigest() for p in folder.rglob('*.py')}
    prompt=REPOSITORY/'ContextAgent/prompt/baselines/icl_zs.txt';result['ContextAgent'][str(prompt.relative_to(REPOSITORY))]=hashlib.sha256(prompt.read_bytes()).hexdigest()
    return result

def credentials():
    # Read only known credentials; no shell execution or interpolation.
    if os.environ.get('GEMINI_API_KEY') or os.environ.get('GOOGLE_API_KEY'):return
    from dotenv import dotenv_values
    values=dotenv_values(REPOSITORY/'.env',interpolate=False)
    key=values.get('GEMINI_API_KEY') or values.get('GOOGLE_API_KEY')
    if key:os.environ['GEMINI_API_KEY']=key

def select(which,limit):
    base=ROOT/'dataset/prepared';selection=json.loads((base/'selection.json').read_text());episodes=json.loads((base/'episodes.json').read_text())
    lookup={e['id']:e for e in episodes}
    # HAR pilot is all 20 development episodes; diagnostic is 5 reproducible dev episodes (1 per activity).
    split='development' if which in ['pilot','diagnostic'] else which
    ids=sorted(e for e,s in selection['split'].items() if s==split)
    random.Random(SEED).shuffle(ids)
    if which=='diagnostic':
        chosen=[];seen=set()
        for eid in ids:
            act=lookup[eid]['activity']
            if act not in seen:
                seen.add(act);chosen.append(eid)
        ids=chosen
    if limit is not None:
        if not 1<=limit<=len(ids):raise ValueError('Episode limit outside selected set')
        ids=ids[:limit]
    return [lookup[e] for e in ids]

def _expected_calls_for_episode(approach, episode):
    if approach == 'opencha':
        return 3
    if approach == 'openeda_nocep':
        return len(episode['events']) + 1
    if approach == 'openeda_periodic':
        from approaches.openeda_cep import PeriodicCEPRule, count_rule_triggers
        return len(count_rule_triggers(episode['events'], PeriodicCEPRule()))
    if approach == 'openeda_cep':
        from approaches.openeda_cep import ADLEvidenceCEPRule, count_rule_triggers
        return len(count_rule_triggers(episode['events'], ADLEvidenceCEPRule()))
    return 1


def execute(args):
    episodes=select(args.set,args.limit);approaches=['naive','contextagent','opencha','openeda'] if 'all' in args.approach else args.approach
    if len(set(approaches))!=len(approaches):raise ValueError('Duplicate approaches')
    expected=sum(sum(_expected_calls_for_episode(a,ep) for ep in episodes) for a in approaches)
    has_cep=any(a in ('openeda_nocep','openeda_periodic','openeda_cep') for a in approaches)
    plan={'episodes':len(episodes),'result_rows':len(episodes)*len(approaches),'approaches':approaches,'logical_calls_no_failures':expected,'max_physical_attempts':min(3*expected,MAX_ATTEMPTS),'max_tokens':MAX_TOKENS,'max_usd':MAX_USD,'final_output_tokens':MODELS[args.model]['output_tokens'],'opencha_strategy_tokens':STRATEGY_TOKENS,'opencha_code_tokens':CODE_TOKENS,'task':TASK_VERSION,'presentation_seed':SEED,'real_inference':not args.mock and not args.dry_run}
    print(json.dumps(plan,indent=2),flush=True)
    if args.dry_run:return None
    if not args.mock:
        marker=ROOT/'results/validation.json'
        if not marker.exists():raise SystemExit('Run python validate.py first; no real requests sent.')
        v=json.loads(marker.read_text())
        if not v.get('passed') or v['fingerprint']!=fingerprint() or v['source_hashes']!=sources() or v['data_hash']!=data_hash():raise SystemExit('Code/source changed; run python validate.py before real inference.')
        if args.model=='gemini':credentials()
    directory=ROOT/'results'/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'-'+uuid.uuid4().hex[:8]);directory.mkdir(parents=True)
    cep_note='OpenEDA-NoCEP (cep_rule=None) or OpenEDA-CEP streaming inference with single end registration; no RAG.' if has_cep else 'One decision per episode; no CEP or RAG.'
    manifest={'task':TASK_VERSION,'presentation_seed':SEED,'privacy':'Reference labels/IDs are private evaluation metadata, never adapter inputs.','plan':plan,'mock':args.mock,'set':args.set,'episode_ids':[e['id'] for e in episodes],'model':MODELS[args.model],'code_fingerprint':fingerprint(),'source_hashes':sources(),'data_hash':data_hash(),'python':sys.version,'platform':platform.platform(),'dependencies':sorted(f'{d.metadata["Name"]}=={d.version}' for d in importlib.metadata.distributions()),'created_utc':datetime.now(timezone.utc).isoformat(),'dataset':json.loads((ROOT/'dataset/manifest.json').read_text()),'limitations':['Assigned experimental condition, not verified error occurrence.','Unknown activity; externally supplied episode boundaries. Segmented episodic HAR, not continuous recognition.','No cognitive diagnosis.',cep_note]}
    (directory/'manifest.json').write_text(json.dumps(manifest,indent=2))
    references=json.loads((ROOT/'dataset/prepared/references.json').read_text())
    (directory/'private_references.json').write_text(json.dumps({e['id']:references[e['id']] for e in episodes},indent=2))
    llm=LLM(MODELS[args.model],directory,mock=args.mock);total=plan['result_rows'];start=time.perf_counter();completed=0;failures=0
    console=sys.stdout;is_tty=console.isatty();current_tag=['']
    orig_generate=llm.generate
    def tracked_generate(*gargs,**gkwargs):
        try:
            return orig_generate(*gargs,**gkwargs)
        finally:
            if not args.mock:
                elapsed=time.perf_counter()-start;msg=f'{current_tag[0]} q {llm.calls}/{expected} elapsed {elapsed:.0f}s usd {llm.usd:.4f} failures {failures}'
                if is_tty:print('\r'+msg.ljust(120),end='',file=console,flush=True)
                elif llm.calls%10==0:print(msg,file=console,flush=True)
    llm.generate=tracked_generate
    try:
        with (directory/'execution.log').open('w') as logfile:
            for approach in approaches:
                with contextlib.redirect_stdout(logfile),contextlib.redirect_stderr(logfile):
                    module=importlib.import_module('approaches.'+approach)
                for ep in episodes:
                    current_tag[0]=f'{approach}/{args.model} [ep {completed+1}/{total} {ep["id"]}]'
                    max_calls=max(3,_expected_calls_for_episode(approach,ep)) if approach in ('openeda_nocep','openeda_periodic','openeda_cep') else 3
                    llm.begin(approach+'/'+ep['id'],max_calls=max_calls);before_calls=llm.calls;before_attempts=llm.attempts;before_tokens=llm.tokens;started=time.perf_counter()
                    row={'id':ep['id'],'original_id':references[ep['id']]['original_id'],'reference_activity':references[ep['id']]['activity'],'reference_condition':references[ep['id']]['condition'],'approach':approach,'model':llm.config,'source_events':ep['events'],'status':'ok','decision':None}
                    try:
                        with contextlib.redirect_stdout(logfile),contextlib.redirect_stderr(logfile):result=module.run(public_episode(ep),llm)
                        row.update(result)
                        if 'actions' not in row:raise RuntimeError('Architecture did not return its action execution audit')
                        if row['status']!='ok':failures+=1
                    except Exception as error:
                        row.update(status='failure',error_type=type(error).__name__,error=str(error),tasks=llm.tasks);failures+=1
                    except BaseException as error:
                        row.update(status='interrupted' if isinstance(error,KeyboardInterrupt) else 'halted',error_type=type(error).__name__,tasks=llm.tasks);append(directory/'episodes.jsonl',row);raise
                    row['input_tokens']=sum(c.get('usage',{}).get('input_tokens',0) for c in llm.responses)
                    row['output_tokens']=sum(c.get('usage',{}).get('output_tokens',0) for c in llm.responses)
                    row['inference_s']=sum(c['elapsed_s'] for c in llm.responses)
                    row.update(total_s=time.perf_counter()-started,logical_queries=llm.calls-before_calls,attempts=llm.attempts-before_attempts,charged_or_reserved_tokens=llm.tokens-before_tokens)
                    append(directory/'episodes.jsonl',row);completed+=1;elapsed=time.perf_counter()-start;eta=elapsed*(total-completed)/completed
                    message=f'{approach}/{args.model} [{completed}/{total}] {completed/total:5.0%} elapsed {elapsed:.0f}s ETA {eta:.0f}s q{llm.calls}/{expected} failures {failures}'
                    if is_tty:print('\r'+message.ljust(120),end='',file=console,flush=True)
                    elif not args.mock:print(message,file=console,flush=True)
    finally:
        if is_tty:print(file=console,flush=True)
        (directory/'totals.json').write_text(json.dumps({'logical_queries':llm.calls,'physical_attempts':llm.attempts,'charged_or_reserved_tokens':llm.tokens,'estimated_or_reserved_usd':llm.usd,'wall_s':time.perf_counter()-start,'completed':completed,'failures':failures},indent=2))
        print('Results:',directory,flush=True)
    return directory

def parser():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--model',choices=MODELS,default='gemini');p.add_argument('--approach',nargs='+',choices=['all','naive','contextagent','opencha','openeda','openeda_nosp','openeda_nocep','openeda_periodic','openeda_cep'],default=['naive','openeda']);p.add_argument('--set',choices=['pilot','diagnostic','development','final'],default='pilot');p.add_argument('--limit',type=int);p.add_argument('--mock',action='store_true');p.add_argument('--dry-run',action='store_true');return p
if __name__=='__main__':execute(parser().parse_args())
