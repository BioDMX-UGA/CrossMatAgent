# this is the model to define the agent 

from langchain_openai import ChatOpenAI
from typing import Any, Dict, Iterator, List, Mapping, Optional

from langchain_core.callbacks.manager import CallbackManagerForLLMRun
from langchain_core.language_models.llms import LLM
from langchain_core import tools
# from langchain_core.outputs import GenerationChunk, GenerationOutput
from langchain_openai import ChatOpenAI
# define custom llm 

# class Painter(LLM):
#     def __init_subclass__(cls) -> None:
#         return super().__init_subclass__()
    
#     def __init__(self, *args: Any, **kwargs: Any) -> None:
#         return super().__init__(*args, **kwargs)
    
    
#     def __call__(self, prompt: str, **kwargs: Any) -> GenerationOutput:
#         return super().__call__(prompt, **kwargs)
    























# define test 
if __name__ == "__main__":
    print("testing the src.py file")
    