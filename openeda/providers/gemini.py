"""Native Gemini function calling with strict responses and invocation-level usage."""
import asyncio
from laboratory.decision_protocol import INSTRUCTION, validate_action
from laboratory.inference_audit import Invocation, gemini_usage
from ..models import ActionRequest

class GeminiLLMProvider:
    interface_version = 'native-required-choice-v1'
    def __init__(self, api_key, model_name='gemini-2.5-flash-lite', *, client=None):
        from google import genai
        self.client = client if client is not None else genai.Client(api_key=api_key)
        self.model_name = model_name
        self.calls = []
        self.last_prompt = self.last_response = ''

    async def decide(self, context, available_tools):
        from google.genai import types
        self.last_prompt = (INSTRUCTION + '\nCall Intervene with a nonempty reason for YES. '
                            'For NO call NoAction with a nonempty reason. '
                            'Return exactly one function call, never a textual YES/NO.\nContext:\n' + context)
        declarations = []
        for task in available_tools:
            properties = {k: {'type': 'INTEGER' if v == 'int' else 'STRING'} for k,v in task.parameters_schema.items()}
            declarations.append(types.FunctionDeclaration(name=task.name, description=task.description,
                parameters={'type': 'OBJECT', 'properties': properties, 'required': list(properties)}))
        declarations.append(types.FunctionDeclaration(name='NoAction', description='Record NO: no assistance request.',
            parameters={'type': 'OBJECT', 'properties': {'reason': {'type': 'STRING'}}, 'required': ['reason']}))
        options = {'temperature': 0.0, 'max_output_tokens': 96,
                   'tools': [types.Tool(function_declarations=declarations)] if declarations else None,
                   'automatic_function_calling': types.AutomaticFunctionCallingConfig(disable=True),
                   'tool_config': types.ToolConfig(function_calling_config=types.FunctionCallingConfig(
                       mode='ANY', allowed_function_names=[d.name for d in declarations]))}
        if self.model_name.startswith('gemini-2.5-flash'):
            options['thinking_config'] = types.ThinkingConfig(thinking_budget=0)
        self.last_response = ''
        invocation = Invocation('gemini', self.model_name, 'function_call_decision')
        response, error, raw_response = None, None, None
        try:
            response = await asyncio.to_thread(self.client.models.generate_content, model=self.model_name,
                contents=self.last_prompt, config=types.GenerateContentConfig(**options))
            raw_response = response.model_dump(mode='json') if hasattr(response, 'model_dump') else str(response)
            candidates = getattr(response, 'candidates', None) or []
            if len(candidates) != 1:
                raise ValueError('Expected exactly one Gemini candidate')
            content = getattr(candidates[0], 'content', None)
            parts = getattr(content, 'parts', None) or []
            actions, text = [], []
            for part in parts:
                fc = getattr(part, 'function_call', None)
                if fc:
                    args = dict(fc.args or {})
                    if fc.name == 'NoAction':
                        if set(args) != {'reason'} or not isinstance(args['reason'], str) or not args['reason'].strip():
                            raise ValueError('NoAction requires a nonempty string reason')
                        text.append('NO_ACTION')
                        continue
                    action = ActionRequest(tool_name=fc.name, parameters=args, reasoning=args.get('reason', ''))
                    validate_action(action, {task.name: task for task in available_tools})
                    actions.append(action)
                elif getattr(part, 'text', None):
                    text.append(part.text)
            self.last_response = '\n'.join(text) if not actions else str([a.model_dump() for a in actions])
            if len(parts) != 1 or not getattr(parts[0], 'function_call', None):
                raise ValueError('Expected exactly one decision function call')
            return actions
        except BaseException as exc:
            error = exc
            raise
        finally:
            record = invocation.finish(usage=gemini_usage(response),
                returned_model=getattr(response, 'model_version', None), error=error)
            record.update(prompt=self.last_prompt, response=raw_response, parsed_response=self.last_response,
                          generation={'temperature': 0.0, 'thinking_budget': 0, 'max_output_tokens': 96,
                                      'function_calling_mode': 'ANY', 'interface_version': self.interface_version})
            self.calls.append(record)
