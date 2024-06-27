from typing import Annotated, List, Tuple, Union

import matplotlib.pyplot as plt
from langchain_community.document_loaders import WebBaseLoader
from langchain_community.tools.tavily_search import TavilySearchResults
from langchain_core.tools import tool
from langsmith import trace


from typing import Any, Callable, List, Optional, TypedDict, Union

from langchain.agents import AgentExecutor, create_openai_functions_agent
from langchain.output_parsers.openai_functions import JsonOutputFunctionsParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables import Runnable
from langchain_core.tools import BaseTool
from langchain_core.messages import HumanMessage
from langchain_openai import ChatOpenAI
from langchain_core.pydantic_v1 import BaseModel

from langgraph.graph import END, StateGraph


def create_agent(llm: ChatOpenAI, 
                 tools: list, 
                 system_prompt: str,
                 Add_message: list[MessagesPlaceholder]=[]
                    ) -> Callable[[BaseModel], dict]:
    """Create a function-calling agent and add it to the graph."""
    system_prompt += "\nWork autonomously according to your specialty, using the tools available to you."
    " Do not ask for clarification."
    " Your other team members (and other teams) will collaborate with you with their own specialties."
    # "When you are done, please say 'FINISH'."
    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                system_prompt,
            ),
            MessagesPlaceholder(variable_name="message"),
            MessagesPlaceholder(variable_name="agent_scratchpad"),
        ]
    )
    for message in Add_message:
        prompt.add_message(message) 
    agent = create_openai_functions_agent(llm, tools, prompt)
    executor = AgentExecutor(agent=agent, tools=tools)
    return executor

def create_agent_without_tools(llm: ChatOpenAI, 
                 system_prompt: str,
                 user_prompt: str= None,
                 Add_message: list[MessagesPlaceholder]=[]
                    ) -> Callable[[BaseModel], dict]:
    """Create a function-calling agent and add it to the graph."""
    system_prompt += "\nWork autonomously according to your specialty, using the tools available to you."
    " Do not ask for clarification."
    " Your other team members (and other teams) will collaborate with you with their own specialties."
    msgs = [
            (
                "system",
                system_prompt,
            ),
            MessagesPlaceholder(variable_name="message"),
            # MessagesPlaceholder(variable_name="name"),
        ]
    if user_prompt:
        msgs.insert(1, ("user", user_prompt))
    prompt = ChatPromptTemplate.from_messages(
        msgs
    )
    for message in Add_message:
        prompt.add_message(message) 
    # agent = create_openai_functions_agent(llm, tools, prompt)
    # executor = AgentExecutor(agent=agent, tools=tools)
    executor = prompt | llm
    return executor




def create_team_supervisor(llm: ChatOpenAI, system_prompt, members) -> str:
    """An LLM-based router."""
    options = ["FINISH"] + members
    function_def = {
        "name": "route",
        "description": "Select the next role & the message to send to the next role.",
        "parameters": {
            "title": "routeSchema",
            "type": "object",
            "properties": {
                "next": {
                    "title": "Next",
                    "anyOf": [
                        {"enum": options},
                    ],
                },
                # give the input message to the next agent
                "message": {
                    "title": "Message",
                    "type": "string",
                },
            },
            "required": ["next", "message"],
        },
    }
    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", system_prompt),
            MessagesPlaceholder(variable_name="messages"),
            (
                "system",
                "Given the given overviews, which team member should we send to and the message to send?"
                " Or should we FINISH? Select one of: {options}",
            ),
        ]
    ).partial(options=str(options), team_members=", ".join(members))
    return (
        prompt
        | llm.bind_functions(functions=[function_def], function_call="route")
        | JsonOutputFunctionsParser()
    )
    
    

# test the agent
if __name__ == "__main__":
    # test the create_agent function
    from langchain_openai import ChatOpenAI
    llm = ChatOpenAI(model="gpt-4o")
    members = ["agent1", "agent2", "agent3"]
    system_prompt = "This is a test system prompt."
    agent = create_team_supervisor(llm, system_prompt, members)
    # print(agent)
    resp = agent.invoke([HumanMessage(content="This is a test message. return finish.")])    
    print(resp["next"])

__all__ = ["create_agent", "create_team_supervisor", "create_agent_without_tools"]
    
