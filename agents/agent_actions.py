"""
This file contains the implementation of several actions for a conversational AI agent. These actions include:

1. Describe: This action takes an image as input and generates a description of the patterns present in the image. The description includes a general overview, structure analysis, geometry analysis, and morphological transformation analysis.

2. Architecture: This action analyzes the potential structure of a pattern based on given information. It focuses on the geometric and morphological aspects of the structure of 2-dimensional pattern in terms of shape, size, connectivity, and location of parts.

3. Paint: This action generates an image based on a given prompt. It uses the DALL-E-2 model to generate images that showcase clear mathematical or structural designs, with an emphasis on maintaining connectivity in the patterns.

4. PromptRefinement: This action helps in refining prompts for generating patterns using the DALL-E model. It generates a detailed and clear prompt based on the description of the pattern, ensuring that the generated pattern has clean shapes, sharp contrast, and maintains connectivity throughout the design.

These actions are implemented as subclasses of the `Action` class and have a `run` method that takes input messages and returns the corresponding output.

"""

import asyncio
from PIL import Image
import cv2 as cv
from typing import Optional, Union
from metagpt.actions.action import Action
from metagpt.logs import logger
from metagpt.roles.role import Role
from metagpt.schema import Message
from metagpt.utils.common import encode_image,decode_image
import openai
from openai import APIConnectionError, AsyncOpenAI, AsyncStream
from openai._base_client import AsyncHttpxClientWrapper


from metagpt.llm import BaseLLM 



class ImproveStructure(Action):
    '''This action based on orginal architecture and original architecture & painter's description, provide some detail improve suggestion for the structure.'''
    name:str = "ImproveStructure"
    Prompt_Format:str = '''# Original Architecture:
    {original_architecture}
    # Original Description:
    {original_description}
    # Painter's Description:
    {painter_description}
    # Suggestion:
    '''
    prefix :str = '''Given original Pattern. Based on given original Description. And latest description from painter. Privde some detail improve suggestion for the structure. 
    '''

    async def run(self, messages:list[Message]):
        '''Input should be 3 messages, 1st is the Original architectue, 2nd is the original description, 3rd is the painter's description.'''

        if len(messages) != 3:
            pass
        
        arct = messages[0].content
        
        original_description = messages[1].content
        painter_description = messages[2].content
        try:
            description = await self.llm.aask(self.Prompt_Format.format(original_architecture=arct,original_description=original_description,painter_description=painter_description), system_msgs=[self.prefix])
        except Exception as e:
            description = self.Prompt_Format.format(original_architecture=arct,original_description=original_description,painter_description=painter_description)
            print(description)
            raise e
        return description
    
        



# Define the Describe action
class Describe(Action):
    """
    Action to describe patterns in an image.

    Attributes:
        name (str): The name of the action.
        prefix (str): The prefix message for the action. 

    """

    name:str = "Describe"
    prefix:str = '''Given an image. Analysis the patterns inside.
    1. Describe the pattern in a general way.
    2. Describe the pattern as detail as possible from the perspective of structure. If repeat units appears in the pattern, describe the repeat unit.
    3. Analysis the pattern in a perspective of geometry, seperate the pattern into different geometric parts. If repeat units appears in the pattern, describe the repeat unit.
    4. Based on the geometric analysis, describe the morphological transformation under tension and compression.

    The answer should be follow the format:
    ### General Description:
    ...
    ### Structure Analysis:
    ...
    ### Geometry Analysis:
    ...
    ### Morphological Transformation:
    ...
    '''

    async def run(self, messages:list[Message]):
        """
        Run the Describe action.

        Args:
            messages (Message): The input message containing the image.

        Returns:
            str: The description of the patterns in the image.

        """
        
        image = messages[0].content
        # print(image)
        # Img = decode_image(image)
        # Img.show()
        description = await self.llm.aask(msg='"Based on given image of a pattern, Describer describes the pattern',images=[image], system_msgs=[self.prefix])
        return description



# Define the Architecture action
class Architecture(Action):
    """
    Action to analyze the potential structure of a pattern based on given information.

    Attributes:
        name (str): The name of the action.
        prefix (str): The prefix message for the action.

    """

    name:str = "Architecture"
    prefix:str = '''
    You are professional in prompt engineering and Mechanics. Based on given information, analysis the potential structure of the pattern, which satisfy the given description in both geometric and morphological way. Describe the structure of a 2 dimensional pattern. The description should focus on the description of the geometry of the structure.Describe the potential structure in the information of the description of the shape, size of parts, how parts connected and the location of each part. Bear in mind, make sure the connectivity of parts.
    '''
    Prompt_Format:str= '''Based on given description and Given improvement suggestion(if have). Build the potential strcuture of 2D pattern.
    ## Description:
    {description}
    ## Suggestion:
    {suggest}'''
    async def run(self, messages:list[Message]):
        """
        Run the Architecture action.

        Args:
            messages (Message): The input message containing the prompt.

        Returns:
            str: The analysis of the potential structure of the pattern.

        """
        suggestion =  None if len(messages) < 2 else messages[1].content
        arct = messages[0].content
        description = await self.llm.aask(self.Prompt_Format.format(description=arct,suggest=suggestion), system_msgs=[self.prefix])

        return description


# Define the Paint action
class Paint(Action):
    """
    Action to generate an image based on a given prompt.

    Attributes:
        save_image (bool): Whether to save the generated image.
        name (str): The name of the action.
        model_name (str): The name of the DALL-E model to use.
        Prompt_Format (str): The format for the prompt.

    """

    save_image: bool = True 
    name:str = "Paint"
    model_name:str = "dall-e-2"
    Prompt_Format:str = "No text or characters or any other objects in the image. {input}"
    size :str = "1024x1024"
    def _get_proxy_params(self) -> dict:
        params = {}
        if self.config.proxy:
            params = {"proxies": self.config.llm.proxy}
            if self.config.base_url:
                params["base_url"] = self.config.llm.base_url

        return params
    
    def _make_client_kwargs(self) -> dict:
        # print(self.config)
        kwargs = {"api_key": self.config.llm.api_key, "base_url": self.config.llm.base_url}

        # to use proxy, openai v1 needs http_client
        if proxy_params := self._get_proxy_params():
            kwargs["http_client"] = AsyncHttpxClientWrapper(**proxy_params)

        return kwargs
    
    def __init__(self, **data):
        super().__init__(**data)
        self.aclient = AsyncOpenAI(**self._make_client_kwargs())
        
    
    async def gen_image(
        self,
        prompt: str,
        size: str = "512x512",
        quality: str = "standard",
        model: str = None,
        resp_format: str = "url",
    ) -> list:
        """image generate"""
        assert resp_format in ["url", "b64_json"]
        if not model:
            model = self.model
        res = await self.aclient.images.generate(
            
            model=model, prompt=prompt, size=size, quality=quality, n=1, response_format=resp_format
        )
        imgs = []
        for item in res.data:
            img_url_or_b64 = item.url if resp_format == "url" else item.b64_json
            revised_prompt = item.revised_prompt
            imgs.append([decode_image(img_url_or_b64), revised_prompt])
        return imgs
    
    
    async def run(self, messages:list[Message], *args, **kwargs
                  ):
        """
        Run the Paint action.

        Args:
            prompt (str): The input prompt.

        Returns:
            Image: The generated image.

        """
        
        content = messages[-1].content
        imgs = await self.gen_image(model=self.model_name, prompt=self.Prompt_Format.format(input=content),size=self.size,*args, **kwargs)
        # print(imgs)
        # imgs[0][0].show()
        for img in imgs:
            # run the thresholding convert to black and white
            # print(img)
            img[0] = img[0].convert('1')
        return imgs[0]


class Repair(Action):
    '''
    This action based on painted pattern take the mask to do regenerated the given model
    '''
    def __init__(self, **data):
        super().__init__(**data)
        pass



class PaintPromptTruncation(Action):
    name:str = "PaintPromptTruncation"
    prefix:str = "Based on the description of the pattern, write a detailed and clear prompt for Dalle to generate the pattern. Make sure the prompt is less than 900 characters. Only give the prompt for Dalle."
    
    async def run(self, messages:list[Message]):

        
        content = messages[-1].content
        await self.llm.aask(content, system_msgs=[self.prefix])
        
        return content


# Define the PromptRefinement action
class PromptRefinement(Action):
    """
    Action to refine prompts for generating patterns using the DALL-E model.

    Attributes:
        name (str): The name of the action.
        prefix (str): The prefix message for the action.
        Prompt_Format (str): The format for the prompt.

    """

    name:str = "PromptRefinement"
    prefix :str = '''You are professional in prompt engineering, you can write prompt based for Dalle to generate images. Which is tailored to create distinct 2D patterns that showcase clear mathematical or structural designs, with an added emphasis on maintaining connectivity in the patterns. It specializes in producing patterns that are strictly two-dimensional and ensures that each design maintains continuous connectivity, important for applications like tiling and tessellation. This GPT analyzes key geometric and mathematical elements from a provided image or concept and then generates a new pattern, ensuring it has clean shapes, sharp contrast, and maintains connectivity throughout the design. The patterns resemble scientific diagrams or theoretical models, exclusively in 2D, and are ideal for replication where continuous connectivity is essential. This GPT excels in producing patterns that are intricate, mathematically inspired, visually striking, clearly defined, and consistently interconnected.
    '''

    Prompt_Format:str = '''
    Based on the description of the pattern, write a detailed and clear prompt for Dalle to generate the pattern. Only give the prompt for Dalle. Make sure the prompt is less than 700 characters.
    ### Given Prompt:
    {PROMPT}
    '''

    async def run(self, messages:list[Message]):
        """
        Run the PromptRefinement action.

        Args:
            messages (Message): The input message containing the prompt.

        Returns:
            str: The refined prompt for generating patterns.
            '
        
        We should 

        """
        
        
        prompt = messages[-1].content
        description = await self.llm.aask(self.Prompt_Format.format(PROMPT=prompt), system_msgs=[self.prefix])
        return description


__all__ = ["Architecture", "Paint", "PromptRefinement", "Describe","ImproveStructure","PaintPromptTruncation"]