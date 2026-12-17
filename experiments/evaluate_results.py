#!/usr/bin/env python3
"""Offline evaluation against assigned condition; failures and indeterminate kept explicit."""
import argparse,json
from datetime import datetime,timezone
from pathlib import Path
from settings import ROOT

def divide(a,b):return a/b if b else None

def summarize(rows,expected,references,calls):
    good=[r for r in rows if r.get('status')=='ok' and r.get('decision')];binary=[r for r in good if r['decision']['classification']!='indeterminate'];cm={k:0 for k in ['TN','FP','FN','TP']}
    for r in binary:
        predicted=r['decision']['classification']=='deviation';actual=references[r['id']]['error_condition'];cm[('T' if predicted==actual else 'F')+('P' if predicted else 'N')]+=1
    tp,tn,fp,fn=(cm[k] for k in ['TP','TN','FP','FN']);rec=divide(tp,tp+fn);spec=divide(tn,tn+fp)
    responses=[c for c in calls if c['event']=='response'];usage=[c.get('usage') for c in responses if c.get('usage')]
    return {'expected':expected,'recorded':len(rows),'valid_responses':len(good),'valid_response_rate':divide(len(good),expected),'binary_decisions':len(binary),'binary_coverage':divide(len(binary),expected),
      'indeterminate':len(good)-len(binary),'indeterminate_rate':divide(len(good)-len(binary),expected),'failures_or_missing':expected-len(good),'confusion_matrix_binary_only':cm,
      'accuracy_binary_only':divide(tp+tn,len(binary)),'correct_over_all_expected':divide(tp+tn,expected),'precision':divide(tp,tp+fp),'recall':rec,'specificity':spec,'f1':divide(2*tp,2*tp+fp+fn),
      'balanced_accuracy':(rec+spec)/2 if rec is not None and spec is not None else None,'processing_s':sum(r.get('processing_s',0) for r in rows),
      'logical_queries':sum(r.get('logical_queries',0) for r in rows),'attempts':sum(c['event']=='request' for c in calls),'input_tokens':sum(u['input_tokens'] for u in usage),'output_tokens':sum(u['output_tokens'] for u in usage),
      'inference_s':sum(c.get('elapsed_s',0) for c in calls if c['event'] in ['response','failure']),'missing_usage_responses':sum('usage' not in c or c.get('usage_known') is False for c in responses)}

def evaluate_deviations(directory):
    directory=Path(directory);manifest=json.loads((directory/'manifest.json').read_text())
    from run_experiments import data_hash
    if manifest['data_hash']!=data_hash():raise ValueError('Prepared data/references differ from the run manifest; restore matching data before evaluation')
    refs=json.loads((ROOT/'dataset/prepared/references.json').read_text())
    read=lambda p:[json.loads(l) for l in p.read_text().splitlines()] if p.exists() else []
    rows=read(directory/'episodes.jsonl');calls=read(directory/'calls.jsonl');ids=manifest['episode_ids'];groups={}
    for a in manifest['plan']['approaches']:
        selected=[r for r in rows if r['approach']==a]
        for activity in [None,1,2,3,4,5]:
            selected_ids={e for e in ids if activity is None or refs[e]['activity']==activity}
            rr=[r for r in selected if r['id'] in selected_ids];scopes={a+'/'+eid for eid in selected_ids};cc=[c for c in calls if c['scope'] in scopes]
            groups[a+('/activity-'+str(activity) if activity else '')]=summarize(rr,len(selected_ids),refs,cc)
    report={'mock':manifest['mock'],'reference':'Assigned experimental condition, not adjudicated occurrence of the programmed error.','denominators':'Binary metrics exclude indeterminate and failures; coverage and correct_over_all_expected retain the full expected denominator. Undefined metrics are null, not forced zero.','groups':groups}
    dest=directory/('evaluation-'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ'));dest.mkdir();(dest/'metrics.json').write_text(json.dumps(report,indent=2));print(dest);return report


def summarize_har(rows,ids,references,calls,action_mode=False,parser=None):
    from protocol import CLASS_IDS,parse,parse_har_v1,ACTION_TO_CLASS
    from actions import argument_validation
    parse_decision=parser or (parse if action_mode else parse_har_v1)
    labels=list(CLASS_IDS.values());good=[]
    for r in rows:
        if not r.get('decision') or (not action_mode and r.get('status')!='ok'):continue
        try:parse_decision(json.dumps(r['decision']))
        except (ValueError,TypeError):continue
        good.append(r)
    def prediction(r):
        return ACTION_TO_CLASS.get(r['decision']['action'],'indeterminate') if action_mode else r['decision']['activity']
    classified=[r for r in good if prediction(r)!='indeterminate']
    cm=[[0]*5 for _ in labels]
    for r in classified:
        actual=CLASS_IDS[references[r['id']]['activity']];predicted=prediction(r)
        cm[labels.index(actual)][labels.index(predicted)]+=1
    correct=sum(cm[i][i] for i in range(5));per_class={};precisions=[];recalls=[];f1s=[]
    for i,label in enumerate(labels):
        tp=cm[i][i];pred=sum(cm[j][i] for j in range(5));support=sum(cm[i]);expected=sum(CLASS_IDS[references[e]['activity']]==label for e in ids)
        precision=tp/pred if pred else 0.;recall=tp/support if support else 0.;f1=2*tp/(pred+support) if pred+support else 0.
        precisions.append(precision);recalls.append(recall);f1s.append(f1)
        per_class[label]={'expected_support':expected,'classified_support':support,'correct':tp,'precision':precision,'recall_classified_only':recall,'f1':f1,
                          'correct_over_all_class_episodes':divide(tp,expected)}
    responses=[c for c in calls if c['event']=='response'];usage=[c.get('usage') for c in responses if c.get('usage')]
    result={'expected':len(ids),'recorded':len(rows),'valid_responses':len(good),'valid_response_rate':divide(len(good),len(ids)),
      'classified':len(classified),'coverage':divide(len(classified),len(ids)),'indeterminate':len(good)-len(classified),
      'indeterminate_rate':divide(len(good)-len(classified),len(ids)),'failures_or_missing':len(ids)-len(good),
      'accuracy_classified_only':divide(correct,len(classified)),'correct_over_all_expected':divide(correct,len(ids)),
      'precision_macro':sum(precisions)/5 if classified else None,'recall_macro':sum(recalls)/5 if classified else None,'f1_macro':sum(f1s)/5 if classified else None,
      'confusion_matrix':{'labels':labels,'true_rows_predicted_columns':cm},'per_class':per_class,
      'logical_queries':len({c['logical_call'] for c in calls if c['event']=='request' and 'logical_call' in c}) if any(c['event']=='request' and 'logical_call' in c for c in calls) else sum(r.get('logical_queries',0) for r in rows),'attempts':sum(c['event']=='request' for c in calls),
      'input_tokens':sum(u['input_tokens'] for u in usage),'output_tokens':sum(u['output_tokens'] for u in usage),
      'processing_s':sum(r.get('processing_s',0) for r in rows),'inference_s':sum(c.get('elapsed_s',0) for c in calls if c['event'] in ['response','failure']),
      'wall_s_sum':sum(r.get('total_s',0) for r in rows),'missing_usage_responses':sum('usage' not in c or c.get('usage_known') is False for c in responses)}

    if action_mode:
        executions=[e for r in rows for e in r.get('actions',[])]
        arg_valid=sum(argument_validation(r['decision']['action'],r['decision']['arguments'])['valid'] for r in classified)
        attempted=sum(bool(e.get('attempted')) for e in executions)
        succeeded=sum(e.get('status')=='executed' and e.get('success') is True for e in executions)
        result['action_execution']={'selected_requests':len(classified),'no_action':len(good)-len(classified),
          'arguments_valid':arg_valid,'arguments_invalid':len(classified)-arg_valid,'argument_valid_rate':divide(arg_valid,len(classified)),
          'technical_attempts':attempted,'technical_successes':succeeded,'technical_success_rate':divide(succeeded,attempted),
          'invalid_argument_blocks':sum(e.get('status')=='invalid_arguments' for e in executions),
          'execution_failed_or_unknown':sum(e.get('status')=='execution_failed_or_unknown' for e in executions),
          'selected_without_successful_execution':sum(not any(e.get('status')=='executed' and e.get('success') and e['action']==r['decision']['action'] for e in r.get('actions',[])) for r in classified)}
    return result


def evaluate_har(directory,manifest):
    from run_experiments import data_hash
    if manifest['data_hash']!=data_hash():raise ValueError('Prepared data differ from run manifest')
    refs=json.loads((directory/'private_references.json').read_text())
    original_refs=json.loads((ROOT/'dataset/prepared/references.json').read_text())
    if refs!={e:original_refs[e] for e in manifest['episode_ids']}:raise ValueError('Private reference snapshot differs from verified prepared references')
    def read(p):return [json.loads(l) for l in p.read_text().splitlines()] if p.exists() else []
    rows=read(directory/'episodes.jsonl');calls=read(directory/'calls.jsonl');ids=manifest['episode_ids']
    # Reject duplicates/unexpected records rather than silently changing denominators.
    keys=[(r['approach'],r['id']) for r in rows]
    if len(keys)!=len(set(keys)) or any(e not in ids or a not in manifest['plan']['approaches'] for a,e in keys):raise ValueError('Duplicate or unexpected episode rows')
    from protocol import parse,parse_har_v1,parse_har_v2
    action_mode=manifest['task'] in ['har-actions-v2','har-actions-direct-v3']
    decision_parser=parse_har_v2 if manifest['task']=='har-actions-v2' else (parse if action_mode else parse_har_v1)
    groups={}
    for a in manifest['plan']['approaches']:
        for tag,subset in [('',ids)]+[('/activity-'+str(i),[e for e in ids if refs[e]['activity']==i]) for i in range(1,6)]+[('/condition-'+c,[e for e in ids if refs[e]['condition']==c]) for c in ['adl_noerror','adl_error']]:
            selected_ids=set(subset);scopes={a+'/'+e for e in subset}
            g=summarize_har([r for r in rows if r['approach']==a and r['id'] in selected_ids],subset,refs,[c for c in calls if c['scope'] in scopes],action_mode=action_mode,parser=decision_parser)
            if '/activity-' in tag:
                # Per-activity precision/recall/F1 are available in the global per_class table;
                # a subset with one true class would make five-class macro averages misleading.
                for name in ['precision_macro','recall_macro','f1_macro']:g.pop(name)
            groups[a+tag]=g
    report={'task':manifest['task'],'mock':manifest['mock'],'reference':('Original scripted activity identity; condition is only a private subgroup. '+('Action-to-class mapping defines the prediction. Selection correctness and HAR accuracy are the same quality decision, not independent metrics.' if action_mode else 'HAR v1 direct class prediction.')),
      'denominators':'Accuracy/macros use structurally valid selected decisions and five fixed classes; no-action and invalid/missing decisions are excluded from that conditional denominator. Argument or execution failures do not erase a valid action selection. failures_or_missing counts response failures/missing decisions, not technical action failures. All-expected correctness and coverage retain every selected episode. Undefined per-class ratios are zero when some predictions exist; no predictions yields null accuracy/macros.',
      'groups':groups}
    dest=directory/('evaluation-'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ'));dest.mkdir();(dest/'metrics.json').write_text(json.dumps(report,indent=2));print(dest);return report


def evaluate(directory):
    directory=Path(directory);manifest=json.loads((directory/'manifest.json').read_text())
    if manifest.get('task') in ['har-episodic-v1','har-actions-v2','har-actions-direct-v3']:return evaluate_har(directory,manifest)
    if 'task' in manifest:raise ValueError('Unsupported task version')
    return evaluate_deviations(directory)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('directory',type=Path);evaluate(p.parse_args().directory)
