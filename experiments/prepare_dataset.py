#!/usr/bin/env python3
"""Download/verify originals, normalize without domain feature extraction, participant split."""
import argparse, csv, hashlib, io, json, random, urllib.request, zipfile
from datetime import datetime
from pathlib import Path
from settings import ROOT, SEED
from knowledge import SENSORS
BASE = ROOT/'dataset'

def dump(path, obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n')

def download():
    BASE.mkdir(exist_ok=True)
    metadata=BASE/'zenodo_record.json'
    if not metadata.exists(): metadata.write_bytes(urllib.request.urlopen('https://zenodo.org/api/records/15712834',timeout=60).read())
    record=json.loads(metadata.read_text())
    for f in record['files']:
        p=BASE/f['key']
        if not p.exists(): p.write_bytes(urllib.request.urlopen(f['links']['self'],timeout=60).read())
        algorithm,expected=f['checksum'].split(':')
        if hashlib.new(algorithm,p.read_bytes()).hexdigest()!=expected: raise ValueError('Checksum mismatch: '+p.name)
    return record

def parse_rows(text):
    events, removed, issues=[],[],[]
    previous=None;seen={}
    for line,row in enumerate(csv.DictReader(io.StringIO(text)),2):
        if None in row or set(row)!={'date','time','sensor','message'}: raise ValueError('Malformed CSV row')
        stamp=datetime.fromisoformat(row['date']+'T'+row['time']);sensor=row['sensor'].strip();value=row['message'].strip()
        if sensor=='E01':
            removed.append({'line':line,'record':row,'reason':'experimental instruction marker; excluded from model and timing origin'})
            continue
        if previous is not None and stamp<previous:issues.append({'line':line,'type':'timestamp_regression'})
        previous=stamp
        if sensor not in SENSORS or SENSORS[sensor].get('documented_identity') is False:issues.append({'line':line,'type':'undocumented_sensor','sensor':sensor})
        key=(stamp.isoformat(),sensor,value)
        if key in seen:issues.append({'line':line,'type':'exact_duplicate_retained','first_line':seen[key]})
        seen.setdefault(key,line)
        events.append({'timestamp':stamp.isoformat(),'sensor':sensor,'value':value,'source_line':line})
    # Stable chronological order; original CSV and line numbers remain in audit.
    events.sort(key=lambda r:(r['timestamp'],r['source_line']))
    if not events:raise ValueError('Episode has no legitimate observations')
    t0=datetime.fromisoformat(events[0]['timestamp'])
    public=[{'t':round((datetime.fromisoformat(e['timestamp'])-t0).total_seconds(),6),'sensor':e['sensor'],'value':e['value']} for e in events]
    return public,events,removed,issues

def prepare():
    record=download();episodes=[];refs={};audits={}
    for condition in ['adl_noerror','adl_error']:
        z=zipfile.ZipFile(BASE/(condition+'.zip'))
        for name in sorted(z.namelist()):
            if not name.endswith('.csv'):continue
            participant,task=Path(name).stem.split('.');activity=int(task[1:]);eid='ep'+hashlib.sha256(name.encode()).hexdigest()[:12]
            events,original,removed,issues=parse_rows(z.read(name).decode('utf-8-sig'))
            episodes.append({'id':eid,'activity':activity,'events':events})
            refs[eid]={'participant':participant,'activity':activity,'condition':condition,'error_condition':condition=='adl_error','original_id':name}
            audits[eid]={'original_events':original,'excluded_instruction_records':removed,'issues':issues}
    groups={c:sorted({r['participant'] for r in refs.values() if r['condition']==c}) for c in ['adl_noerror','adl_error']}
    if set(groups['adl_noerror'])&set(groups['adl_error']):raise ValueError('Participant identifiers overlap across archives; identity must be resolved before splitting')
    rng=random.Random(SEED);development=[]
    for group in groups.values():development+=rng.sample(group,2)
    split={eid:('development' if r['participant'] in development else 'final') for eid,r in refs.items()}
    pilot=[]
    for activity in range(1,6):
        for condition in ['adl_noerror','adl_error']:
            choices=sorted(e['id'] for e in episodes if e['activity']==activity and split[e['id']]=='development' and refs[e['id']]['condition']==condition)
            pilot.append(choices[0])
    prepared=BASE/'prepared';prepared.mkdir(exist_ok=True)
    dump(prepared/'episodes.json',episodes);dump(prepared/'references.json',refs);dump(prepared/'audit.json',audits)
    dump(prepared/'selection.json',{'seed':SEED,'development_participants':development,'pilot':pilot,'split':split})
    manifest={'source':'https://zenodo.org/records/15712834','article':'https://pmc.ncbi.nlm.nih.gov/articles/PMC2759863/',
      'original_files':{f['key']:{'md5':f['checksum'],'sha256':hashlib.sha256((BASE/f['key']).read_bytes()).hexdigest()} for f in record['files']},
      'participants':len(set(r['participant'] for r in refs.values())),'episodes':len(episodes),'retained_events':sum(len(e['events']) for e in episodes),
      'excluded_instruction_events':sum(len(a['excluded_instruction_records']) for a in audits.values()),'issues':{k:sum(i['type']==k for a in audits.values() for i in a['issues']) for k in ['timestamp_regression','exact_duplicate_retained','undocumented_sensor']},
      'notes':['Normal/error labels indicate assigned experimental condition, not verified participant errors.','Participant groups may have cohort differences; split is by participant.','No reference or file/participant ID is passed to a model. Absolute dates removed to avoid cohort leakage.']}
    dump(BASE/'manifest.json',manifest)
    print(json.dumps({k:manifest[k] for k in ['participants','episodes','retained_events','excluded_instruction_events','issues']},indent=2))
    return manifest
if __name__=='__main__':prepare()
