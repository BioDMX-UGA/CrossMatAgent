from .tools import *
from .agents import *


import operator
from pathlib import Path


# the team
# Supervisor: based on all the messages, decide whether the job is finished or not


class Team_State(TypedDict):
    messages: Annotated[List[BaseMessage], operator.add]
    team_members: str
    next: str
    current_files: str
    
    
# define members of the team
llm = ChatOpenAI(model="gpt-4o")

# define Describer
Describer_system_prompt = '''Given an image. Analyze the patterns inside.
    1. Describe the pattern in a general way.
    2. Describe the pattern as detail as possible from the perspective of structure. If repeat units appears in the pattern, describe the repeat unit.
    3. Analysis the pattern in a perspective of geometry, seperate the pattern into different geometric parts. If repeat units appears in the pattern, describe the repeat unit.
    4. Based on the geometric analysis, describe the morphological transformation under tension and compression.
    '''
# describer output parser and formatter
# Define your desired data structure.
class Description(BaseModel):
    General_Description: str
    Structure_Analysis: str
    Geometry_Analysis: str
    Morphological_Transformation: str
    
create_describer = create_agent(llm = llm, 
                                system_prompt = Describer_system_prompt, 
                                output_parser = lambda x: Description(**x), 
                                output_formatter = lambda x: x.dict())


# define Architect
Architect_system_prompt = "You are an architect. Given the following user request, respond with the worker to act next. Each worker will perform a task and respond with their results and status. When finished, respond with FINISH."
                         




super_visor_llm = ChatOpenAI(model="gpt-4o")
supervisor = create_team_supervisor(llm = super_visor_llm, 
                                    system_prompt = "You are a supervisor tasked with managing a conversation between the following workers: {team_members}. Given the following user request, respond with the worker to act next. Each worker will perform a task and respond with their results and status. When finished, respond with FINISH.", 
                                    members = ["DocWriter", "NoteTaker", "ChartGenerator"])



