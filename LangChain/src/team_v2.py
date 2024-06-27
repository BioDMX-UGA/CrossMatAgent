from .agents import *

# here build the team with describer with supervisor 
import operator
from pathlib import Path
from typing import List, Optional
from typing import Annotated, Sequence, TypedDict
from langchain_core.messages import BaseMessage, HumanMessage,AIMessage,ToolMessage
from langchain_openai import ChatOpenAI
from langchain_core.pydantic_v1 import BaseModel
import functools




# the team
# Supervisor: based on all the messages, decide whether the job is finished or not


class State(BaseModel):
    message: List[BaseMessage] # why need to be list of BaseMessage -> see the message place holder then you will know
    name: str
    send_to: Optional[str] = None

class Env(BaseModel):
    messages: List[BaseMessage] = []
    team_members: List[str]
    team_state: int = 0

    def _next_state(self):
        self.team_state += 1
        if self.team_state >= len(self.team_members):
            self.team_state = 0
        return self.team_state
    def __call__(self, msg:State):
        msg = msg.copy()
        self.messages.append(msg)
        return_msg = msg.copy()
        
        # # set the send to 
        if msg.name == "Human" or msg.name == "user":
            self.team_state = 0
            return_msg.send_to = self.team_members[self.team_state]
            self._next_state()
        elif msg.send_to != None:
=======
        # if the message is huamn message
        if msg.name == 'Human':
            self.team_state = self.team_members.index(msg.send_to)
            print(msg.send_to)
            return msg
        if msg.send_to != None:
            if msg.send_to == "END":
                msg = State(message = self.messages, name = "Supervisor", send_to = "END")
            self.team_state = self.team_members.index(msg.send_to)
            return_msg.send_to = self.team_members[self.team_state]
            self._next_state()
        else:
            return_msg.send_to = self.team_members[self.team_state]
            self._next_state()
        if return_msg.send_to == "END":
            return_msg.message = [x.message[0] for x in self.messages]
            # print("*"*20)
            # for x in return_msg.message:
            #     print(x)
            # print("*"*20)
        # the kill switch
        if len(self.messages) > 15:
            return_msg.message = [HumanMessage(content="The team has reached the maximum number of messages. Go FINISH.")]
        print(return_msg.name, return_msg.send_to,len(self.messages),len(return_msg.message),'State: ',self.team_state)
        return dict(return_msg)
        
=======
            msg.send_to = self.team_members[self.team_state]
            if self.team_state == len(self.team_members) - 1:
                msg = State(message = self.messages, name = "Supervisor", send_to = "END")
            self._next_state()
            return msg
    

def create_team_env(members):
    team_members = members + ["END"]
    team_state = 0
    env = Env(messages = [], team_members = team_members, team_state = team_state)
    return env 


 
team_members = ["Describer", "Architect", "Builder"]
team_state = 0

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
    
from langchain_core.output_parsers import JsonOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_core.pydantic_v1 import BaseModel, Field
from langchain_openai import ChatOpenAI

# parser = JsonOutputParser()
llm_describer = ChatOpenAI(model="gpt-4o")
describer = create_agent_without_tools(llm = llm_describer.with_structured_output(Description), 
                        system_prompt = Describer_system_prompt, 
                        )


def describer_agent(state):
    
    name = 'Describer'
    agent = describer#|parser
    message = state.message
    # print("In Describer")
    result = agent.invoke(message)
    # print(result)
    return {"message": [AIMessage(content=str(result),name=name)], 'name':name,'send_to': None} # this have strucutred output, so the content of the message is the result of the agent


# define Architect
Architect_system_prompt = "You are professional in prompt engineering and Mechanics. Based on given information, analysis the potential structure of the pattern, which satisfy the given description in both geometric and morphological way. Describe the 2 dimensional pattern. The description should focus on the description of the geometry of the structure.Describe the potential structure in the information of the description of the shape, size of parts, how parts connected and the location of each part. Bear in mind, make sure the connectivity of parts"

llm_architect = ChatOpenAI(model="gpt-4o")                         
architect = create_agent_without_tools(llm = llm_architect,
                        system_prompt = Architect_system_prompt)
def architect_agent(state):
    name = 'Architect'
    agent = architect
    result = agent.invoke(state.message)
    # print(result.schema())
    # print(result.content)
    return {"message": [AIMessage(content=str(result.content),name=name)], 'name':name,'send_to': None} # here use result.content to get the content of the message


Builder_system_prompt = "You are professional in prompt engineering, you can write prompt based for Dalle to generate images. Which is tailored to create distinct strcuture of 2D patterns that showcase clear mathematical or structural designs, with an added emphasis on maintaining connectivity in the patterns. It specializes in producing patterns that are strictly two-dimensional and ensures that each design maintains continuous connectivity, important for applications like tiling and tessellation. This GPT analyzes key geometric and mathematical elements from a provided image or concept and then generates a new pattern, ensuring it has clean shapes, sharp contrast, and maintains connectivity throughout the design. The patterns resemble scientific diagrams or theoretical models, exclusively in 2D, and are ideal for replication where continuous connectivity is essential. This GPT excels in producing patterns that are intricate, mathematically inspired, visually striking, clearly defined, and consistently interconnected. Use black as solid color and white as background color.\nThe view angle is 2D, no 3D simulation or effect.\n Then draw the pattern based on the prompt. Also give the revised prompt from Dalle.\n Output format \n ## Image \n ![image](url) \n ## Revised Prompt \n revised prompt"
# The prompt should no more than 900 tokens. 


from langchain_community.utilities.dalle_image_generator import DallEAPIWrapper
from langchain_core.prompts import PromptTemplate
from langchain_openai import ChatOpenAI
from langchain_core.tools import tool
import openai
from langchain_core.pydantic_v1 import BaseModel
import os

class ImageDesc(BaseModel):
    model:str = "dall-e-3" # dall-e-3 dall-e-2
    prompt :str
    size :str = "1024x1024" 
    n:int=1
    response_format: str = "url"
class ImageResponse(BaseModel):
        b64_json :Optional[str]
        url:Optional[str]
        revised_prompt:str
@tool
def dallewraper(prompt:str,model:str = 'dall-e-3',size:str = '1024x1024',response_format:str = 'url',n:int = 1)->list[BaseModel]:
    '''This tool is a wrapper for the DallE API. It takes an image description and returns the image.
    ImageDesc = {
        model:str = "dall-e-3" or "dall-e-2"
        prompt:str
        size:str = "1024x1024"
        n:int
        response_format:str = "url"
    }'''
    # print("Calling Dalle")
    client = openai.Client(api_key=os.getenv('OPENAI_API_KEY'))
    message = ImageDesc(prompt=prompt,model=model,size=size,n=n,response_format=response_format)
    # print(message)
    msg = message.dict()
    # print(msg)
    response = client.images.generate(**msg)
    response = ImageResponse(**dict(response.data[0]))
    # print(response.revised_prompt)
    # print(response)
    return str(response.dict())

llm_dalle = ChatOpenAI(model="gpt-4o")
builder = create_agent(llm = llm_dalle,
                            system_prompt = Builder_system_prompt,
                            tools=[dallewraper])



from re import search 
def builder_agent(state):
    name = 'Builder'
    agent = builder
    print("In Builder")
    result = agent.invoke({"message":state.message})
    def parser_result(result):
        url_pattern = r'(https?://\S+)'
        url = search(url_pattern, result)
        # print(url.group(0))
        revised_prompt = search(r'## Revised Prompt\n(.*)', result)
        # print(revised_prompt.group(1))
        
        return url.group(0)[:-1], revised_prompt.group(1)
    url,revised  = parser_result(result['output'])
    return {"message": [HumanMessage(content=[
                                {
                                "type": "image_url",
                                "image_url": {
                                    "url": f"{url}",
                                },
                                }],
                                additional_kwargs={'revised_prompt':revised},name=name)], 'name':name,'send_to': None} # when calling tools, the calling res will go back to the agent, so the content of the message is the result of the tool


# super_visor_llm = ChatOpenAI(model="gpt-4o")
# supervisor = create_team_supervisor(llm = super_visor_llm, 
#                                     system_prompt = "You are a supervisor tasked with managing a conversation between the following workers: {team_members}. Given the following user request, respond with the worker to act next. Each worker will perform a task and respond with their results and status. When finished, respond with FINISH.", 
#                                     members = ["DocWriter", "NoteTaker", "ChartGenerator"])

# define reviewer
Reviewer_system_prompt = f'''You are a reviewer. Based on the description of the pattern, the structure of the pattern and the pattern generated, review the pattern. You will review the whole process, you should check the description and the architecture, and review the pattern generated. You should check whether the pattern generated is consistent with the description and the architecture. If the pattern is not consistent with the description and the architecture, you should give feedback on how to improve the pattern. If the pattern is consistent with the description and the architecture, you should give feedback on the pattern, whether the pattern is good or not, and give suggestions on how to improve the pattern. You should also give feedback on the description and the architecture, whether the description and the architecture are good or not, and give suggestions on how to improve it. If everything is good, go FINISH, and return feddback as None.'''
reviewer_user_instruction = f'''To better determine the quality of process. You should check wheter their job match their instruction.
Describer Instruction: {Describer_system_prompt}
Architect Instruction: {Architect_system_prompt}'''
# Builder Instruction: {Builder_system_prompt}
# <left over prompt> To better provide imrpovement, you should better ask architect to improve only if the structure provided by acrhitect is very good.
llm_reviewer = ChatOpenAI(model="gpt-4o")
reviewer = create_team_supervisor(llm = llm_reviewer,
                                    system_prompt = Reviewer_system_prompt,
                                    members = ["Describer", "Architect"
                                               , "Builder"
                                               ])
def review_agent(state):
    # print(state)
    name = 'Reviewer'
    agent = reviewer
    result = agent.invoke(state.message)
    next_agent = result["next"]
    message = result["message"]
    if next_agent == "FINISH":
        return {"message": [AIMessage(content=message,name=name)],
            'name':name, 'send_to': "FINISH"}
    name_list = [x.name for x in state.message]
    need_message = [msg for msg in state.message if msg.name == next_agent]
    index = name_list.index(next_agent)
    need_message.insert(0, state.message[index-1])
    need_message.append(AIMessage(content=message,name=name))

    return {"message": need_message, 'name':name, 'send_to': next_agent}
    # this have strucutred output, so the content of the message is the result of the agent
=======
Reviewer_system_prompt = '''You are a reviewer. Based on the description of the pattern, the structure of the pattern and the pattern generated, review the pattern. You will review the whole process, and the input pattern from human, you should check the description and the architecture, and review the pattern generated. You should check whether the pattern generated is consistence of description, architecture text and generated image. If there is any inconsistency, you should point out the inconsistency and give the suggestion to improve the pattern. If the pattern is consistent, you should give a positive feedback. If the pattern is not consistent, you should give a negative feedback. You should give the feedback in a professional way. '''
llm_reviewer = ChatOpenAI(model="gpt-4o")
reviewer = create_team_supervisor(llm = llm_reviewer,
                                    system_prompt = Reviewer_system_prompt,
                                    members = ["Describer", "Architect", "Builder"])
def reviewer_agent(state):
    name = 'Reviewer'
    agent = reviewer
    result = agent.invoke(state.message)
    return {"message": [AIMessage(content=str(result),name=name)], 'name':name}


# start define the team
from langgraph.graph import END, StateGraph
from langchain_core.messages import BaseMessage, HumanMessage,AIMessage,ToolMessage

import functools

def review_describer_agent(state):
    # assert 
    print("In Review_describer")
    name = 'Review_describer'
    agent = describer
    message = state.message
    print('*'*20)
    print(message)
    print('*'*20)
    describe_message = agent.invoke([message[-1]])
    new_description = AIMessage(content=str(describe_message),name=name)
    message.append(new_description)
    return {"message": message, 'name':name}
        
    
    
    
def workflow():
    workflow = StateGraph(state_schema=State)
    workflow.add_node("Describer", describer_agent)
    workflow.add_node("Architect", architect_agent)
    workflow.add_node("Builder", builder_agent)
    team_members = ["Describer", "Architect", "Builder"]
    # team_state = 0
    supervisor = create_team_env(team_members)
    workflow.add_node("Supervisor", supervisor)
    workflow.set_entry_point("Supervisor")
    workflow.add_node("Reviewer", review_agent)
    
    # workflow.add_node("Review_describer",review_describer_agent)
    # workflow.add_edge("Review_describer", "Reviewer")

    # add each team member edge to supervisor
    for member in team_members:
        workflow.add_edge(member, "Supervisor")

    # add conditional edge based on send_to
    def router (state):
        if state.send_to == "END":
            return "END"
        return state.send_to
    workflow.add_conditional_edges("Supervisor",
                                lambda state: state.send_to,
                                {
                                        "Describer": "Describer",
                                        "Architect": "Architect",
                                        "Builder": "Builder",
                                        "END": "Reviewer"
                                }
                                )
    workflow.add_conditional_edges("Reviewer",
                                lambda state: 'FINISH' if  state.send_to == 'FINISH'  else 'Review',
                                {
                                        'FINISH': END,
                                        'Review': "Supervisor"
                                }
                                )
    # workflow.add_edge("Reviewer", "Supervisor")
    return workflow, supervisor






__all__ = ["Team_State", "describer_agent", "architect_agent", "builder_agent","workflow","State"]



if __name__ == "__main__":
    state = State(message = "Given an image. Analyze the patterns inside.", name = "Human", send_to = "Describer")
    workflow = workflow()
    app = workflow.compile()
    print(app.__dir__())
    
