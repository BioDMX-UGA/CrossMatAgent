from src.team_v2 import workflow,State


print(State.schema())
work,supervisor = workflow()
app = work.compile()
# from IPython.display import display, Image
# display(Image(app.get_graph(xray=True).draw_mermaid_png()))

from src.team_v1 import *
from langgraph.errors import GraphRecursionError

from langgraph.graph import END, StateGraph
from langgraph.prebuilt import ToolNode
from langchain_core.messages import HumanMessage
from PIL import Image
import requests
from io import BytesIO
from base64 import b64encode
from pathlib import Path
import os
import json
from requests import get
from datetime import datetime
from openai._exceptions import BadRequestError

import time 
from src.model_gen import getImage



root_path = Path('/Users/jt35560/WorkSpace/GPTs/prj-4-gpt-structured-material/DATABASE')
Input_path = 'Input'
Image_gen_path = 'Image_Generated'
Model_path = 'Model'
meta_data_path = 'metadata'
(root_path / Image_gen_path).mkdir(exist_ok=True)
(root_path / Input_path).mkdir(exist_ok=True)
(root_path / meta_data_path).mkdir(exist_ok=True)

def save_image(msgs, input_name, root_path=root_path, Image_gen_path=Image_gen_path,Input_path=Input_path,meta_data_path=meta_data_path):
    
    msgs[0]['content'][0]['image_url']['url'] = str(Input_path / Path(input_name))
    for i, m in enumerate(msgs):
        if i == 0:
            continue
        if m['type'] == 'human' and m['name'] == 'Builder':
            # print(m)
            if m['content'][0]['type'] == 'image_url':
                url = m['content'][0]['image_url']['url']
                print(url)
                response = get(url)
                img = Image.open(BytesIO(response.content))
                file_name = Path(datetime.now().strftime("%Y%m%d%H%M%S") + '.jpg')
                # print(Image_gen_path / file_name)
                m['content'][0]['image_url']['url'] = str(Image_gen_path / file_name)  
                img.save(root_path / Image_gen_path / file_name)
                
                
    # save metadata
    meta_file_name = Path(datetime.now().strftime("%Y%m%d%H%M%S") + '.json')
    json.dump(msgs, open(root_path / meta_data_path / meta_file_name, 'w'))
    
    # if filename is not initialized
    if not 'file_name' in locals():
        raise ValueError('No image file name found')
    
    # return last image file name & metadata file name
    return  str(Image_gen_path / file_name), str(meta_data_path / meta_file_name)



# open the database
import psycopg2
# import getpass
con = psycopg2.connect(f'host=localhost dbname=tianjiedb user=tianjie password=tianjie_XQWLAB port=5433')
cur = con.cursor()

# this file path 
file_path = os.path.abspath('.')
# print(file_path)
name_path = Path(file_path).parent
input_image_path = name_path / 'collect_image/target'
input_images = filter(lambda x: x.is_file(), input_image_path.iterdir()) 
for input_image in input_images:
    print(input_image)

    input_image_name = str(input_image)
    print(input_image_name)
    image_file_name = input_image.name

    # copy the input image to the input folder
    input_image_path = root_path / Input_path / image_file_name
    _image = Image.open(input_image_name)
    _image.save(input_image_path)

    image_input = getImage(input_image_name)
    os.makedirs('output', exist_ok=True)
    for i in range(30):
        print(f"iteration {i}",'*'*20)
        time1 = datetime.now()
        try:
            work,supervisor = workflow()
            app = work.compile()
            for s in app.stream(
                    image_input,
                    {"recursion_limit": 25}
                    ):
                    time.sleep(1)
                    if "__end__" not in s:
                        role = s[list(s.keys())[0]]['name']
                        # if role !='Supervisor':
                        # # print(s[list(s.keys())[0]]['messages'][0].content)    
                        #     print(s)
        except AttributeError:
            print("Attribute Error")
            pass
        except BadRequestError:
            print("Bad Request Error")
            pass
        except GraphRecursionError:
            print("Graph Recursion Error, End of the conversation")
            pass
        except ValueError as e:
            print(e)
            continue
        # prepare the data based on supervisor's messages 
        message_data = supervisor.messages # states
        messages = [x.message[0] for x in message_data]
        msgs = [x.dict() for x in messages]

        try:
            gen_image_path, meta_data_path = save_image(msgs, image_file_name)
        except ValueError:
            print('No image file name found')
            continue
        
        except Exception as e:
            print(e)
            continue
        time_tag = str(datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
        cur.execute(f'''BEGIN;
-- Get the next available id
WITH next_id_cte AS (
    SELECT COALESCE(MAX(id), 0) + 1 AS next_id FROM MySchema.MultiAgentResult
)
-- Insert a new row using the obtained id
INSERT INTO MySchema.MultiAgentResult (id, INPUT, time, GENERATED, OUTPUT)
SELECT next_id, \'{str(Path(Input_path)/image_file_name)}\', \'{time_tag}\', \'{gen_image_path}\', \'{meta_data_path}\'
FROM next_id_cte;
COMMIT;''')  
        
    
        
        
        
        
