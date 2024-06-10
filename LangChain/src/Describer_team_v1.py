from agents import *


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


class Team_State(TypedDict):
    messages: List[BaseMessage]
    name: str
    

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
    
from langchain_core.output_parsers import JsonOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_core.pydantic_v1 import BaseModel, Field
from langchain_openai import ChatOpenAI

parser = JsonOutputParser()
describer = create_agent_without_tools(llm = llm.with_structured_output(Description), 
                        system_prompt = Describer_system_prompt, 
                        )


def describer_agent(state):
    name = 'Describer'
    agent = describer#|parser
    # message = state['messages'][-1]
    # print(message)
    result = agent.invoke(state)
    # result = parser.parse(result)
    result = result.dict()
    # print(result)
    return {"messages": [AIMessage(content=str(result), name=name)]}



# define Architect
Architect_system_prompt = "You are professional in prompt engineering and Mechanics. Based on given information, analysis the potential structure of the pattern, which satisfy the given description in both geometric and morphological way. Describe the 2 dimensional pattern. The description should focus on the description of the geometry of the structure.Describe the potential structure in the information of the description of the shape, size of parts, how parts connected and the location of each part. Bear in mind, make sure the connectivity of parts"
                         
architect = create_agent_without_tools(llm = llm,
                        system_prompt = Architect_system_prompt)
def architect_agent(state):
    name = 'Architect'
    agent = architect
    result = agent.invoke(state)
    # print(result.schema())
    return {"messages": [AIMessage(content=result.content, name=name)]} # here use result.content to get the content of the message


Builder_system_prompt = "You are professional in prompt engineering, you can write prompt based for Dalle to generate images. Which is tailored to create distinct strcuture of 2D patterns that showcase clear mathematical or structural designs, with an added emphasis on maintaining connectivity in the patterns. It specializes in producing patterns that are strictly two-dimensional and ensures that each design maintains continuous connectivity, important for applications like tiling and tessellation. This GPT analyzes key geometric and mathematical elements from a provided image or concept and then generates a new pattern, ensuring it has clean shapes, sharp contrast, and maintains connectivity throughout the design. The patterns resemble scientific diagrams or theoretical models, exclusively in 2D, and are ideal for replication where continuous connectivity is essential. This GPT excels in producing patterns that are intricate, mathematically inspired, visually striking, clearly defined, and consistently interconnected. Use black as solid color and white as background color.\nThe prompt should no more than 900 tokens. The view angle is 2D, no 3D simulation or effect.\n Then draw the pattern based on the prompt."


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
    client = openai.Client(api_key=os.getenv('OPENAI_API_KEY'))
    message = ImageDesc(prompt=prompt,model=model,size=size,n=n,response_format=response_format)
    # print(message)
    msg = message.dict()
    # print(msg)
    response = client.images.generate(**msg)
    class Response(BaseModel):
        b64_json :Optional[str]
        url:Optional[str]
        revised_prompt:str
    response = Response(**dict(response.data[0]))
    print(response)
    return AIMessage(content=str(response.dict()),name='Dalle')

llm_dalle=llm.bind_tools([dallewraper])
builder = create_agent(llm = llm,
                            system_prompt = Builder_system_prompt,
                            tools=[dallewraper])
 
def builder_agent(state):
    name = 'Builder'
    agent = builder
    result = agent.invoke(state)
    print(result)
    return {"messages": [AIMessage(content=str(result), name=name)]} # when calling tools, the calling res will go back to the agent, so the content of the message is the result of the tool


# super_visor_llm = ChatOpenAI(model="gpt-4o")
# supervisor = create_team_supervisor(llm = super_visor_llm, 
#                                     system_prompt = "You are a supervisor tasked with managing a conversation between the following workers: {team_members}. Given the following user request, respond with the worker to act next. Each worker will perform a task and respond with their results and status. When finished, respond with FINISH.", 
#                                     members = ["DocWriter", "NoteTaker", "ChartGenerator"])







from langgraph.graph import END, StateGraph
from langgraph.prebuilt import ToolNode


workflow = StateGraph(Team_State)
workflow.add_node("Describer", describer_agent)
workflow.add_node("Architect", architect_agent)
workflow.add_node("Builder", builder_agent)
# workflow.add_node("Supervisor", supervisor)
workflow.set_entry_point("Describer")
# workflow.add_node('tools',ToolNode([dallewraper]))

workflow.add_edge("Describer", "Architect")
workflow.add_edge("Architect", "Builder")
workflow.add_edge('Builder', END)
# workflow.add_edge('tools',END)


app = workflow.compile()


# if __name__ == "__main__":
#     # app.invoke(image_input)
#     for s in app.stream(image_input,
#         {"recursion_limit": 150},
#     ):
#         if "__end__" not in s:
#             print(s)
#             print("---")   



from PIL import Image
import requests
from io import BytesIO
from base64 import b64encode
name = '/work/xqwlab/tianjie/WorkSpace/PRJ_4_LLM_META/collect_image/test4.jpg'
with open(name, "rb") as image_file:
    base64_image = b64encode(image_file.read()).decode('utf-8')
# print(base64_image)

image_input = {"messages": [HumanMessage(content=[
        {
          "type": "image_url",
          "image_url": {
            "url": f"data:image/jpeg;base64,{base64_image}",
          },
        },
    ])], 'name':['user']}
# print(image_input)
    
# display the image
# from IPython.display import Image, display
from PIL import Image

graph = app.get_graph(xray=True).draw_mermaid_png()
from io import BytesIO
Image.open(BytesIO(graph)).save('graph.png')



messages = app.invoke(image_input)

# for s in app.stream(
#     image_input,
#     {"recursion_limit": 150},
# ):
#     if "__end__" not in s:
#         print(s)
#         print("---")

print('*'*100, messages)