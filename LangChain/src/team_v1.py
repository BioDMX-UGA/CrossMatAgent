from .agents import *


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
    name: List[str]
    

# define members of the team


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
    # message = state['messages'][-1]
    # print(message)
    result = agent.invoke(state)
    # result = parser.parse(result)
    result = result.dict()
    # print(result)
    return {"messages": [AIMessage(content=str(result))], 'name':[name]}



# define Architect
Architect_system_prompt = "You are professional in prompt engineering and Mechanics. Based on given information, analysis the potential structure of the pattern, which satisfy the given description in both geometric and morphological way. Describe the 2 dimensional pattern. The description should focus on the description of the geometry of the structure.Describe the potential structure in the information of the description of the shape, size of parts, how parts connected and the location of each part. Bear in mind, make sure the connectivity of parts"

llm_architect = ChatOpenAI(model="gpt-4o")                         
architect = create_agent_without_tools(llm = llm_architect,
                        system_prompt = Architect_system_prompt)
def architect_agent(state):
    name = 'Architect'
    agent = architect
    result = agent.invoke(state)
    # print(result.schema())
    return {"messages": [result], 'name':[name]} # here use result.content to get the content of the message


Builder_system_prompt = "You are professional in prompt engineering, you can write prompt based for Dalle to generate images. Which is tailored to create distinct strcuture of 2D patterns that showcase clear mathematical or structural designs, with an added emphasis on maintaining connectivity in the patterns. It specializes in producing patterns that are strictly two-dimensional and ensures that each design maintains continuous connectivity, important for applications like tiling and tessellation. This GPT analyzes key geometric and mathematical elements from a provided image or concept and then generates a new pattern, ensuring it has clean shapes, sharp contrast, and maintains connectivity throughout the design. The patterns resemble scientific diagrams or theoretical models, exclusively in 2D, and are ideal for replication where continuous connectivity is essential. This GPT excels in producing patterns that are intricate, mathematically inspired, visually striking, clearly defined, and consistently interconnected. Use black as solid color and white as background color.\nThe prompt should no more than 900 tokens. The view angle is 2D, no 3D simulation or effect.\n Then draw the pattern based on the prompt. Also give the revised prompt from Dalle.\n Output format \n ## Image \n ![image](url) \n ## Revised Prompt \n revised prompt"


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
        # AIMessage(content=str(response.dict()),name='Dalle')

llm_dalle = ChatOpenAI(model="gpt-4o")
# llm_dalle = llm_dalle.with_structured_output(ImageResponse)
builder = create_agent(llm = llm_dalle,
                            system_prompt = Builder_system_prompt,
                            tools=[dallewraper])
 
def builder_agent(state):
    name = 'Builder'
    agent = builder
    result = agent.invoke(state)
    print(result)
    return {"messages": [result], 'name':[name]} # when calling tools, the calling res will go back to the agent, so the content of the message is the result of the tool


# super_visor_llm = ChatOpenAI(model="gpt-4o")
# supervisor = create_team_supervisor(llm = super_visor_llm, 
#                                     system_prompt = "You are a supervisor tasked with managing a conversation between the following workers: {team_members}. Given the following user request, respond with the worker to act next. Each worker will perform a task and respond with their results and status. When finished, respond with FINISH.", 
#                                     members = ["DocWriter", "NoteTaker", "ChartGenerator"])



__all__ = ["Team_State", "describer_agent", "architect_agent", "builder_agent"]


if __name__ == "__main__":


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
    from pathlib import Path
    import os
    # this file path 
    file_path = os.path.abspath(__file__)
    # print(file_path)
    name_path = Path(file_path).parent.parent.parent
    name = name_path / 'collect_image/test4.jpg'
    name = str(name)
    print(name)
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
        ])], 'name':'user'}
    # print(image_input)
        
    # display the image
    # from IPython.display import Image, display
    from PIL import Image

    graph = app.get_graph(xray=True).draw_mermaid_png()
    from io import BytesIO
    Image.open(BytesIO(graph)).save('graph.png')



    # messages = app.invoke(image_input)

    import logging
    from logging.handlers import RotatingFileHandler

    # Create a custom logger
    logger = logging.getLogger('my_logger')
    logger.setLevel(logging.DEBUG)
    # Create handlers
    console_handler = logging.StreamHandler()
    file_handler = RotatingFileHandler('my_log.log', maxBytes=2000, backupCount=5)

    console_handler.setLevel(logging.DEBUG)
    file_handler.setLevel(logging.ERROR)

    # Create formatters and add it to handlers
    formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
    console_handler.setFormatter(formatter)
    file_handler.setFormatter(formatter)

    # Add handlers to the logger
    logger.addHandler(console_handler)
    logger.addHandler(file_handler)


    for s in app.stream(
        image_input,
        {"recursion_limit": 150},
    ):
        if "__end__" not in s:
            print(s)
            logger.info(str(s))
            print("---")


    from re import search
    def parser_result(result):
        url_pattern = r'(https?://\S+)'
        url = search(url_pattern, result)
        # print(url.group(0))
        revised_prompt = search(r'## Revised Prompt\n(.*)', result)
        # print(revised_prompt.group(1))
        
        return url.group(0)[:-1], revised_prompt.group(1)

    # link, revised_prompt = parser_result(s['output'])
    link,revised_prompt= parser_result(s[list(s.keys())[0]]['messages'][0]['output'])

    print(link)
    image = Image.open(BytesIO(requests.get(link).content))
    image.show()
    print(revised_prompt)