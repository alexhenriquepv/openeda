import google.generativeai as genai
from typing import List, Dict, Any
import json
import os
from ..interfaces import LLMProvider, ActionTask
from ..models import ActionRequest

class GeminiLLMProvider:
    def __init__(self, api_key: str, model_name: str = "gemini-2.5-flash"):
        genai.configure(api_key=api_key)
        self.model = genai.GenerativeModel(model_name)

    async def decide(self, context: str, available_tools: List[ActionTask]) -> List[ActionRequest]:
        # 1. Convert ActionTasks to Gemini Tools format
        gemini_tools = self._convert_tools(available_tools)
        
        # 2. Prepare the prompt
        # We need to guide Gemini to use the tools based on the context
        prompt = f"""
        You are an intelligent agent operating in an IoT environment.
        Your goal is to analyze the event context and decide if any action is needed.
        
        Context:
        {context}
        
        If an action is necessary, call the appropriate tool. If no action is needed, just respond with "NO_ACTION".
        """
        
        try:
            # 3. Generate content with tools
            response = self.model.generate_content(
                prompt,
                tools=gemini_tools if gemini_tools else None,
                tool_config={'function_calling_config': 'AUTO'}
            )
            
            # 4. Parse response for tool calls
            return self._parse_response(response)
        except Exception as e:
            print(f"[GeminiLLMProvider] Error: {e}")
            return []

    def _convert_tools(self, tasks: List[ActionTask]) -> List[Any]:
        if not tasks:
            return []
        
        tools = []
        for task in tasks:
            # Simple type mapping for this demo
            props = {}
            for name, type_str in task.parameters_schema.items():
                if type_str == "int":
                    props[name] = genai.protos.Schema(type=genai.protos.Type.INTEGER)
                elif type_str == "str":
                    props[name] = genai.protos.Schema(type=genai.protos.Type.STRING)
                else:
                    props[name] = genai.protos.Schema(type=genai.protos.Type.STRING) # Fallback

            # Create a function declaration for each task
            func_decl = genai.protos.FunctionDeclaration(
                name=task.name,
                description=task.description,
                parameters=genai.protos.Schema(
                    type=genai.protos.Type.OBJECT,
                    properties=props,
                    required=list(task.parameters_schema.keys())
                )
            )
            tools.append(func_decl)
        
        # Gemini expects a tool object wrapping function declarations
        return [genai.protos.Tool(function_declarations=tools)]

    def _parse_response(self, response) -> List[ActionRequest]:
        requests = []
        
        # Extract metadata (token usage)
        usage = {}
        if hasattr(response, "usage_metadata"):
            usage = {
                "prompt_tokens": response.usage_metadata.prompt_token_count,
                "candidates_tokens": response.usage_metadata.candidates_token_count,
                "total_tokens": response.usage_metadata.total_token_count
            }

        for candidate in response.candidates:
            for part in candidate.content.parts:
                if part.function_call:
                    fc = part.function_call
                    # Extract arguments
                    args = {}
                    for key, value in fc.args.items():
                        args[key] = value
                    
                    requests.append(ActionRequest(
                        tool_name=fc.name,
                        parameters=args,
                        reasoning="Gemini decided to call this tool.",
                        metadata=usage
                    ))
        return requests
