"""Audited bounded transport. Mock mode never opens an HTTP connection."""
import json,os,time
import requests
from settings import ROOT,MAX_TOKENS,MAX_ATTEMPTS,MAX_USD
from protocol import SCHEMA,MOCK_DECISION,SYSTEM

def append(path,obj):
    with path.open('a') as f:
        f.write(json.dumps(obj,ensure_ascii=False,allow_nan=False)+'\n');f.flush();os.fsync(f.fileno())

class BudgetStop(BaseException):pass

class LLM:
    def __init__(self,config,directory,mock=False):
        self.config=config.copy();self.directory=directory;self.mock=mock;self.scope='';self.calls=0;self.attempts=0;self.tokens=0;self.usd=0.;self.episode_calls=0;self.max_episode_calls=3;self.tasks=[];self.responses=[]
    def begin(self,scope,max_calls=3):self.scope=scope;self.episode_calls=0;self.max_episode_calls=max_calls;self.tasks=[];self.responses=[]
    def generate(self,messages,stage='decision',cap=None):
        cap=cap or self.config['output_tokens'];self.episode_calls+=1
        if self.episode_calls>self.max_episode_calls:raise BudgetStop('Episode logical call limit exceeded')
        # Conservative byte bound; never silently truncate model inputs.
        bound=len(json.dumps(messages,ensure_ascii=False).encode())+cap
        if bound>self.config['context_window']:raise ValueError('Conservative context capacity exceeded; no truncation performed')
        worst=((bound-cap)*self.config['input_price']+cap*self.config['output_price'])/1e6
        if self.tokens+bound>MAX_TOKENS or self.usd+worst>MAX_USD:raise BudgetStop('Global token/USD ceiling reached')
        self.calls+=1
        for attempt in range(3):
            if self.attempts>=MAX_ATTEMPTS:raise BudgetStop('Global attempt ceiling reached')
            if self.tokens+bound>MAX_TOKENS or self.usd+worst>MAX_USD:raise BudgetStop('Retry budget ceiling reached')
            self.attempts+=1;started=time.perf_counter()
            req={'event':'request','scope':self.scope,'stage':stage,'logical_call':self.calls,'attempt':attempt+1,'model':self.config,'cap':cap,'messages':messages}
            append(self.directory/'calls.jsonl',req)
            try:
                result=self.fake(stage) if self.mock else self.request(messages,stage,cap)
            except BaseException as exc:
                self.tokens+=bound;self.usd+=worst
                append(self.directory/'calls.jsonl',{'event':'failure','scope':self.scope,'stage':stage,'elapsed_s':time.perf_counter()-started,'error_type':type(exc).__name__,'reserved_tokens':bound,'reserved_usd':worst})
                # Unknown completion/timeout/interruption is not reissued automatically.
                raise
            result.update(event='response',scope=self.scope,stage=stage,elapsed_s=time.perf_counter()-started)
            append(self.directory/'calls.jsonl',result)
            self.responses.append(result)
            if result.get('retryable'):
                self.tokens+=bound;self.usd+=worst
                if attempt<2:time.sleep(1);continue
                raise RuntimeError('Provider unavailable after bounded attempts')
            if result.get('provider_error'):raise RuntimeError('Provider rejected request; see sanitized response log')
            usage=result['usage']
            if result.get('usage_known',True):
                self.tokens+=usage['input_tokens']+usage['output_tokens'];self.usd+=(usage['input_tokens']*self.config['input_price']+usage['output_tokens']*self.config['output_price'])/1e6
            else:
                self.tokens+=bound;self.usd+=worst
            if result['truncated']:raise RuntimeError('Truncated response; native planning must stop')
            return result['text']
    def fake(self,stage):
        text=MOCK_DECISION
        if stage=='opencha_strategy':text='Decision: Retrieve all available sensor events and expected activity procedure.'
        if stage=='opencha_code':text="```python\nevents = self.execute_task('GetSensorEvents', [])\nprocedure = self.execute_task('GetActivityProcedure', [])\n```"
        return {'text':text,'usage':{'input_tokens':0,'output_tokens':0},'truncated':False,'raw':{'mock':True},'model_version':'mock'}
    def request(self,messages,stage,cap):
        cfg=self.config
        if cfg['provider']=='gemini':
            key=os.environ.get('GEMINI_API_KEY') or os.environ.get('GOOGLE_API_KEY')
            if not key:raise ValueError('GEMINI_API_KEY is missing')
            gen={'temperature':cfg['temperature'],'maxOutputTokens':cap}
            if stage not in ['opencha_strategy','opencha_code']:gen.update(responseMimeType='application/json',responseJsonSchema=SCHEMA)
            payload={'systemInstruction':{'parts':[{'text':messages[0]['content']}]},'contents':[{'role':'user','parts':[{'text':m['content']} for m in messages[1:]]}],'generationConfig':gen}
            response=requests.post('https://generativelanguage.googleapis.com/v1beta/models/'+cfg['model']+':generateContent',headers={'x-goog-api-key':key},json=payload,timeout=(10,180))
        else:
            payload={'model':cfg['model'],'messages':messages,'stream':False,'keep_alive':'30s','options':{'temperature':cfg['temperature'],'num_ctx':cfg['context_window'],'num_predict':cap,'num_batch':128,'seed':42}}
            if stage not in ['opencha_strategy','opencha_code']:payload['format']=SCHEMA
            response=requests.post('http://localhost:11434/api/chat',json=payload,timeout=(10,180))
        if response.status_code in [429,500,502,503,504]:return {'retryable':True,'status':response.status_code,'truncated':False}
        if not response.ok:
            message=response.text[:2000]
            for secret in [os.environ.get('GEMINI_API_KEY'),os.environ.get('GOOGLE_API_KEY')]:
                if secret:message=message.replace(secret,'[REDACTED]')
            return {'provider_error':True,'status':response.status_code,'message':message,'truncated':False}
        raw=response.json()
        append(self.directory/'calls.jsonl',{'event':'provider_raw','scope':self.scope,'stage':stage,'raw':raw})
        if cfg['provider']=='gemini':
            candidates=raw.get('candidates',[])
            if len(candidates)!=1:raise ValueError('Expected one candidate')
            c=candidates[0];usage=raw.get('usageMetadata',{});u={'input_tokens':usage.get('promptTokenCount',0),'output_tokens':usage.get('candidatesTokenCount',0)+usage.get('thoughtsTokenCount',0)}
            known='promptTokenCount' in usage and 'candidatesTokenCount' in usage
            text=''.join(p.get('text','') for p in c.get('content',{}).get('parts',[]) if not p.get('thought'));trunc=c.get('finishReason')=='MAX_TOKENS';version=raw.get('modelVersion')
        else:
            known='prompt_eval_count' in raw and 'eval_count' in raw
            u={'input_tokens':raw.get('prompt_eval_count',0),'output_tokens':raw.get('eval_count',0)};text=raw.get('message',{}).get('content','');trunc=raw.get('done_reason')=='length';version=raw.get('model')
        return {'text':text,'usage':u,'usage_known':known,'truncated':trunc,'raw':raw,'model_version':version}
