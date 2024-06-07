from typing import Annotated, List, Tuple, Union

import matplotlib.pyplot as plt
from langchain_community.document_loaders import WebBaseLoader
from langchain_community.tools.tavily_search import TavilySearchResults
from langchain_core.tools import tool
from langsmith import trace

tavily_tool = TavilySearchResults(max_results=5)


@tool
def scrape_webpages(urls: List[str]) -> str:
    """Use requests and bs4 to scrape the provided web pages for detailed information."""
    loader = WebBaseLoader(urls)
    docs = loader.load()
    return "\n\n".join(
        [
            f'<Document name="{doc.metadata.get("title", "")}">\n{doc.page_content}\n</Document>'
            for doc in docs
        ]
    )
    
    
    


from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Dict, Optional

from langchain_experimental.utilities import PythonREPL
from typing_extensions import TypedDict

_TEMP_DIRECTORY = TemporaryDirectory()
WORKING_DIRECTORY = Path(_TEMP_DIRECTORY.name)


@tool
def create_outline(
    points: Annotated[List[str], "List of main points or sections."],
    file_name: Annotated[str, "File path to save the outline."],
) -> Annotated[str, "Path of the saved outline file."]:
    """Create and save an outline."""
    with (WORKING_DIRECTORY / file_name).open("w") as file:
        for i, point in enumerate(points):
            file.write(f"{i + 1}. {point}\n")
    return f"Outline saved to {file_name}"


@tool
def read_document(
    file_name: Annotated[str, "File path to save the document."],
    start: Annotated[Optional[int], "The start line. Default is 0"] = None,
    end: Annotated[Optional[int], "The end line. Default is None"] = None,
) -> str:
    """Read the specified document."""
    with (WORKING_DIRECTORY / file_name).open("r") as file:
        lines = file.readlines()
    if start is not None:
        start = 0
    return "\n".join(lines[start:end])


@tool
def write_document(
    content: Annotated[str, "Text content to be written into the document."],
    file_name: Annotated[str, "File path to save the document."],
) -> Annotated[str, "Path of the saved document file."]:
    """Create and save a text document."""
    with (WORKING_DIRECTORY / file_name).open("w") as file:
        file.write(content)
    return f"Document saved to {file_name}"


@tool
def edit_document(
    file_name: Annotated[str, "Path of the document to be edited."],
    inserts: Annotated[
        Dict[int, str],
        "Dictionary where key is the line number (1-indexed) and value is the text to be inserted at that line.",
    ],
) -> Annotated[str, "Path of the edited document file."]:
    """Edit a document by inserting text at specific line numbers."""

    with (WORKING_DIRECTORY / file_name).open("r") as file:
        lines = file.readlines()

    sorted_inserts = sorted(inserts.items())

    for line_number, text in sorted_inserts:
        if 1 <= line_number <= len(lines) + 1:
            lines.insert(line_number - 1, text + "\n")
        else:
            return f"Error: Line number {line_number} is out of range."

    with (WORKING_DIRECTORY / file_name).open("w") as file:
        file.writelines(lines)

    return f"Document edited and saved to {file_name}"


# Warning: This executes code locally, which can be unsafe when not sandboxed

repl = PythonREPL()


@tool
def python_repl(
    code: Annotated[str, "The python code to execute to generate your chart."]
):
    """Use this to execute python code. If you want to see the output of a value,
    you should print it out with `print(...)`. This is visible to the user."""
    try:
        result = repl.run(code)
    except BaseException as e:
        return f"Failed to execute. Error: {repr(e)}"
    return f"Successfully executed:\n```python\n{code}\n```\nStdout: {result}"





# from langchain.chains import LLMChain
from langchain_community.utilities.dalle_image_generator import DallEAPIWrapper
from langchain_core.prompts import PromptTemplate
from langchain_openai import ChatOpenAI
from langchain_core.tools import tool
import openai
from langchain_core.pydantic_v1 import BaseModel
import os
import dotenv
dotenv.load_dotenv("../.env.sh")
from typing import Union, Optional,Annotated
from typing import Sequence, TypedDict


class ImageDesc(BaseModel):
    model:str = "dall-e-3" # dall-e-3 dall-e-2
    prompt :str
    size :str = "1024x1024" 
    n:int=1
    response_format: str = "url"

class StateType(TypedDict):
    messages: Sequence[BaseModel]
    state: str
from PIL import Image
from io import BytesIO
from base64 import b64decode

@tool
def dallewraper(prompt:str,model:str = 'dall-e-3',size:str = '1024x1024',response_format:str = 'b64_json',n:int = 1)->list[BaseModel]:
    '''This tool is a wrapper for the DallE API. It takes an image description and returns the image.
    ImageDesc = {
        model:str = "dall-e-3" or "dall-e-2"
        prompt:str
        size:str = "1024x1024" or "1024x1024"
        n:int
        response_format:str = "url" or "b64_json"    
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
        def out_put(self)->Image:
            if self.url:
                return  BytesIO(requests.get(self.url).content))
            elif self.b64_json:
                return Image.open(BytesIO(b64decode(self.b64_json)))
            else:
                return None
    response = Response(**dict(response.data[0]))
    
    return response.dict()

__all__ = ["scrape_webpages", "create_outline", "read_document", "write_document", "edit_document", "python_repl"]