import asyncio
from typing import Iterable, Type

from metagpt.actions import Action,UserRequirement
from metagpt.logs import logger
from metagpt.roles import Role
from metagpt.roles.role import RoleReactMode
from metagpt.schema import Message
from metagpt.utils.common import encode_image,decode_image
from metagpt import llm
from pathlib import Path
import datetime 
from metagpt.environment import Environment

from metagpt.llm import BaseLLM

import os
from .agent_actions import *
import json


class Logger():
    name:str ='DefaultLogger'
    infos:dict = {}

    def __init__(self,name:str):
        self.name = name
        # self.infos = {}
    
    def info(self,msg,ohters:dict={}):
        role = msg.role
        content = msg.content
        action = msg.cause_by
        
        if role not in self.infos:
            self.infos['role'] = [role]
        else:
            self.infos['role'].append(role)
            
        if content not in self.infos:
            self.infos['content'] = [content]
        else:
            self.infos['content'].append(content)
            
        if action not in self.infos:
            self.infos['action'] = [action]
        else:
            self.infos['action'].append(action)
            
        for k,v in ohters.items():
            if k not in self.infos:
                self.infos[k] = [v]
            else:
                self.infos[k].append(v) 
            
    def save(self,preffix:str = '',dire = '.'):
        with open(os.path.join(dire,f'{preffix}{self.name}.json'),'w') as f:
            json.dump(self.infos,f)
        
        
        
        
        

class Painter(Role):
    name: str = "Painter"
    profile: str = "Painter"
    goal: str = "You should follow the prompt to generate a 2D pattern in a plane.  "
    constraints: str = "You can only generate 2D patterns in a plane, and the patterns should be simple and regular. No 3D effect or shading is allowed. Makesure the image generated not in a very large file size, keep less than 1MB. The view angle is 2D"
    desc: str = ""
    is_human: bool = False
    role_id: str = ""
    states: list[str] = []
    # react_mode: RoleReactMode = (
    #     RoleReactMode.BY_ORDER
    # )
    
    

    def __init__(self,model_name, **kwargs):
        super().__init__(**kwargs)
        self.set_actions([Paint(model_name=model_name)]) # only one action
        self._watch([PromptRefinement]) # only watch prompt 
        self.log = Logger(name='PainterLog')
    
    async def _observe(self) -> int:
        await super()._observe()
        # accept messages sent (from opponent) to self, disregard own messages from the last round
        return len(self.rc.news)
    
    
    async def _act(self) -> Message:
        '''Painter only need to draw the pattern and no need to consider the history.'''
        logger.info(f"{self._setting}: to do {self.rc.todo}({self.rc.todo.name})")
        
        todo = self.rc.todo
        
        mem = self.rc.memory.get()[-1]
        
        # print('#'*20,mem.content, '#'*20)
        image,revised = await todo.run([mem])
        msg = Message(content=encode_image(image),
                    #   dict(image=encode_image(image),revised_prompt = revised),
                      role=self.profile, cause_by=todo, content_type="image") 
        
        self.log.info(msg,{'revised_prompt':revised})

        self.rc.memory.add(msg)
        
        return msg
    
    
class Architeturer(Role):

    name: str = "Architeturer"
    profile: str = "Architeturer"
    goal: str = "You are professional in prompt engineering and Mechanics. Based on given information, analysis the potential structure of the pattern, which satisfy the given description in both geometric and morphological way. Describe the 2 dimensional pattern. The description should focus on the description of the geometry of the structure.Describe the potential structure in the information of the description of the shape, size of parts, how parts connected and the location of each part. Bear in mind, make sure the connectivity of parts"
    constraints: str = "You will not use 3D parts or 3D description."
    desc: str = ""
    is_human: bool = False
    role_id: str = ""
    states: list[str] = []
    # react_mode: RoleReactMode = (
    #     RoleReactMode.BY_ORDER
    # )
    

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.set_actions([ImproveStructure,Architecture]) # two actions
        self._watch([Describe]) # need to watch the description and user requirement 

        self.log = Logger(name='ArchiteturerLog')
    
    async def get_news(self):
        
        news = self.rc.memory.get()
        # news = self.rc.news
        c_news = dict(
            self = [],
            watching = []
        )
        
        c_news['self'] = [n for n in news if ( n.sent_from in [x.name  for x in self.actions]) ]
        # print('#'*20,[n.sent_from for n in news], '#'*20)
        # print('#'*20,[x.name  for x in self.actions], '#'*20)
        
        c_news['watching'] = [n for n in news if (n.cause_by in  self.rc.watch) ]
        
        return c_news
    
    
    async def react(self) -> Message:
        """Entry to one of three strategies by which Role reacts to the observed Message"""
        # if self.rc.react_mode == RoleReactMode.REACT:
        #     rsp = await self._react()
        # elif self.rc.react_mode == RoleReactMode.BY_ORDER:
        #     rsp = await self._act_by_order()
        # elif self.rc.react_mode == RoleReactMode.PLAN_AND_ACT:
        #     rsp = await self._plan_and_act()
        # else:
        #     raise ValueError(f"Unsupported react mode: {self.rc.react_mode}")
        
        rsp = await self._act_by_order()
        self._set_state(state=-1)  # current reaction is complete, reset state to -1 and todo back to None
        return rsp  
    
    
    async def _act_by_order(self) -> Message:
        print('act by order','#'*20)
        news = await self.get_news()
        """switch action each time by order defined in _init_actions, i.e. _act (Action1) -> _act (Action2) -> ..."""
        start_idx = self.rc.state if self.rc.state >= 0 else 0  # action to run from recovered state
        if len(news['self']) == 0:
            start_idx = 1
        rsp = Message(content="No actions taken yet")  # return default message if actions=[]
        for i in range(start_idx, len(self.states)):
            self._set_state(i)
            rsp = await self._act()
        return rsp  # return output from the last action
    
    
    async def _act(self) -> Message:
        '''Based on the architecture '''
        
        
        logger.info(f"{self._setting}: to do {self.rc.todo}({self.rc.todo.name})")
        todo = self.rc.todo
        print('#'*20, todo.name,self.rc.state, '#'*20)
        
        news = await self.get_news()
        message = []
        
        # make decision based on state 
        if self.rc.state ==0:
            # do imprve structure
            ## add original Image, Last description, Last Architecture
            try:
                message.append(news['self'][0]) # add last architecture
                message.append(news['watching'][0]) # add UserRequirement
                message.append(news['watching'][-1]) # add last description
                
            except IndexError:
                raise IndexError("No enough information to do the action")
        elif self.rc.state == 1:
            # do architecture
            ##  Last Architecture , last description, last ImproveStructure
            try:
                if len(news['watching']) > 0: 
                    message.append(news['watching'][-1])
                if len(news['self']) > 0:
                    message.append(news['self'][-1]) # add last ImproveStructure    
            except IndexError:
                raise IndexError("No enough information to do the action")
            
        # print('#'*20, len(message), '#'*20)
        

        description = await todo.run(message)
        msg = Message(content=description, role=self.profile, cause_by=todo, content_type="text") 
        
        self.log.info(msg)
        self.rc.memory.add(msg)
        
        return msg
    

class Describer(Role):
    name: str = "Describer"
    profile: str = "Describer"
    goal: str = '''
    Given an image. Analyze the patterns inside.
    1. Describe the pattern in a general way.
    2. Describe the pattern as detail as possible from the perspective of structure. If repeat units appears in the pattern, describe the repeat unit.
    3. Analysis the pattern in a perspective of geometry, seperate the pattern into different geometric parts. If repeat units appears in the pattern, describe the repeat unit.
    4. Based on the geometric analysis, describe the morphological transformation under tension and compression.

    The answer should be follow the format:
    # General Description:
    ...
    # Structure Analysis:
    ...
    # Geometry Analysis:
    ...
    # Morphological Transformation:
    ...
    '''
    constraints: str = ""
    desc: str = ""
    is_human: bool = False

    role_id: str = ""
    states: list[str] = []
    # react_mode: RoleReactMode = (
    #     RoleReactMode.BY_ORDER
    # )
    

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.set_actions([Describe])
        self._watch([Paint])
        self.log = Logger(name='DescriberLog')
        
    # def _watch(self, actions: Iterable[type[Action]] | Iterable[Action]):
    #     return super()._watch(actions)
    
    async def _observe(self) -> int:
        await super()._observe()
        # accept messages sent (from opponent) to self, disregard own messages from the last round
    
        return len(self.rc.news)
    
    async def _think(self) -> bool:
        return await super()._think()
    
    
    async def _act(self) -> Message:
        '''Describer only need to describe the pattern and no need to consider the history.'''
        logger.info(f"{self._setting}: to do {self.rc.todo}({self.rc.todo.name})")
        todo = self.rc.todo
        print('#'*20, todo.name,self.rc.state, '#'*20)
        mem = self.rc.memory.get()[-1]
        description = await todo.run([mem])
        msg = Message(content=description, role=self.profile, cause_by=todo, content_type="text") 
        self.log.info(msg)
        self.rc.memory.add(msg)
        
        return msg  
    
class Refiner(Role):
    name: str = "Refiner"
    profile: str = "Refiner"
    goal: str = "You are professional in prompt engineering, you can write prompt based for Dalle to generate images. Which is tailored to create distinct strcuture of 2D patterns that showcase clear mathematical or structural designs, with an added emphasis on maintaining connectivity in the patterns. It specializes in producing patterns that are strictly two-dimensional and ensures that each design maintains continuous connectivity, important for applications like tiling and tessellation. This GPT analyzes key geometric and mathematical elements from a provided image or concept and then generates a new pattern, ensuring it has clean shapes, sharp contrast, and maintains connectivity throughout the design. The patterns resemble scientific diagrams or theoretical models, exclusively in 2D, and are ideal for replication where continuous connectivity is essential. This GPT excels in producing patterns that are intricate, mathematically inspired, visually striking, clearly defined, and consistently interconnected. Use black as solid color and white as background color."
    constraints: str = "The prompt should no more than 900 tokens. The view angle is 2D, no 3D simulation or effect."
    desc: str = ""
    is_human: bool = False

    role_id: str = ""
    states: list[str] = []
    # react_mode: RoleReactMode = (
    #     RoleReactMode.BY_ORDER
    # )
    

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.set_actions([PromptRefinement])
        self._watch([Architecture])
        self.log = Logger(name='RefinerLog')
        
    # def _watch(self, actions: Iterable[type[Action]] | Iterable[Action]):
    #     return super()._watch(actions)
    
    
    async def _observe(self) -> int:
        await super()._observe()
        # accept messages sent (from opponent) to self, disregard own messages from the last round
        return len(self.rc.news)
    
        
    async def _act(self) -> Message:
        logger.info(f"{self._setting}: to do {self.rc.todo}({self.rc.todo.name})")
        todo = self.rc.todo
        mem = self.rc.memory.get()[-1]
        description = await todo.run([mem])
        msg = Message(content=description, role=self.profile, cause_by=todo, content_type="text") 
        self.log.info(msg)
        self.rc.memory.add(msg)
        

        return msg
    





    
__all__ = ['Painter', 'Architeturer', 'Describer', 'Refiner']