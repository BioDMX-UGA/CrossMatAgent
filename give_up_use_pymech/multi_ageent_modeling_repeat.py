from metagpt.actions import Action, UserRequirement
from metagpt.team import Team   
from metagpt.logs import logger
from metagpt.environment import Environment
from metagpt.roles.role import Role
from metagpt.roles import ProductManager
from metagpt.schema import Message
from metagpt.utils.common import encode_image ,decode_image
from metagpt import llm
from pathlib import Path
from PIL import Image
import openai
import datetime 
from agents.agents import Painter,Refiner,Architeturer,Describer
from agents.agent_actions import *
from metagpt.config2 import Config

gpt4t = Config.default()
gpt4r = Config.default()
gpt4r.llm.model = "gpt-4-turbo-preview"  # Modify model to "gpt-4-refiner-preview
gpt4r.llm.temperature = 0.9
gpt4r.llm.max_token = 900
gpt4t.llm.model = "gpt-4-turbo-preview"  # Modify model to "gpt-4-turbo-preview
gpt4v = Config.default()
gpt4v.llm.model = "gpt-4-vision-preview"  # Modify model to "gpt-4-turbo-preview


import os
import pyvista as pv
import numpy as np
import matplotlib.pyplot as plt
import tempfile
from ansys.mapdl.reader import save_as_archive
pv.start_xvfb()
import cv2 as cv


for _ in range(10):
    image = encode_image(Image.open('collect_image/test2.jpg'))
    idea = 'data:image/png;base64,{image}'

    from datetime import datetime
    
    name = datetime.now().strftime("%Y%m%d%H%M%S")
    save_dir = f'models/{name}'
    os.makedirs(save_dir,exist_ok=True)
    
    describer = Describer(config = gpt4v,name = 'describer',n=3)
    architecturer = Architeturer(config = gpt4t,name = 'architecturer',n=3)
    refiner = Refiner(config = gpt4r,name = 'refiner',n=3)
    painter = Painter(model_name = 'dall-e-3', config = gpt4v,name = 'painter',n=3) 

    envir = Environment(desc="Based on given image of a pattern, Describer describes the pattern,Architecturer designs the pattern, Painter paints the pattern, Refiner refines the pattern.Create only 2D patterns")
    envir.add_roles([describer,architecturer,refiner,painter])
    # print(env.context.cost_manager)
    team = Team(investment=20,roles=[describer,architecturer,refiner,painter],environment=envir)
    await team.run(idea=image,send_to='describer',n_round=20)
    
    describer.log.save(dire = save_dir)
    architecturer.log.save(dire = save_dir)
    refiner.log.save(dire = save_dir)
    painter.log.save(dire = save_dir)
    # Manager.log.save()

    imgs = []

    for _i, x in enumerate(describer.rc.history,start=1):
        if x.role=='Painter':
            print(f"Round {_i} : {x.content}")
            imgs.append(decode_image(x.content))
            
    print(imgs)

    

    models = []

    archive_files = []
    for i_,img_ in enumerate(imgs,0):
        mat = np.array(img_)
        
        
        kernel = np.ones((8,8),np.float32)/64
        mat = cv.filter2D(mat,-1,kernel)    
        
        
        mat = cv.cvtColor(mat, cv.COLOR_BGR2GRAY)

        img = mat[256:-256,256:-256]
        img = np.where(img>127,0,1)
        image = np.ones((img.shape[0],img.shape[1]+12))
        image[:,6:-6] = img
        # plt.imshow(image)
        # plt.show()
        model = image[...,np.newaxis]
        model = np.repeat(model, 1, axis=-1)
        model = np.pad(model,pad_width=1,mode='constant',constant_values=0)
        # save the image
        cv.imwrite(f'{save_dir}/{i_}.png',mat)
        print(np.unique(model[-1]))
        print(model.shape)

        print(len(np.where(model==1)[0]))
        grid =pv.ImageData(
            dimensions=np.array(model.shape),#+1,
            spacing = (0.1,0.1,0.1),
            origin = (0,0,0)
        )

        # grid.cell_data['values'] = model.flatten(order='F') # build solid model
        # model = grid.threshold(1)
        # model = model.extract_largest()
        
        
        grid.point_data['values'] = model.flatten(order='F') # this is 2D simulation shell model
        model = grid.contour([0.5])
        model = model.extract_largest()
        
        # model.plot()


        model_file = os.path.join(f'{save_dir}', f'{i_}-model.vtk')
        model.save(model_file, binary=False)
        
        models.append(model_file)

        archive_file = os.path.join(f'{save_dir}',f'{i_}-model.cdb')
        print(archive_file)
        save_as_archive(archive_file,model)
        archive_files.append(os.path.abspath(archive_file))
        
