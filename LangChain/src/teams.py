from .tools import *
from .agents import *


import operator
from pathlib import Path




class Team_State(TypedDict):
    messages: Annotated[List[BaseMessage], operator.add]
    team_members: str
    next: str
    current_files: str
    
    
# define members of the team
llm = ChatOpenAI(model="gpt-4o")
# define Architect
Architect = create_agent(llm = llm, 
                         




super_visor_llm = ChatOpenAI(model="gpt-4o")
supervisor = create_team_supervisor(llm = super_visor_llm, 
                                    system_prompt = "You are a supervisor tasked with managing a conversation between the following workers: {team_members}. Given the following user request, respond with the worker to act next. Each worker will perform a task and respond with their results and status. When finished, respond with FINISH.", 
                                    members = ["DocWriter", "NoteTaker", "ChartGenerator"])



