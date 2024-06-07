from metagpt.actions import Action
from metagpt.roles import Role
from metagpt.schema import Message
from typing import Optional, Union
from metagpt.logs import logger

from metagpt.config2 import Config
import asyncio
from metagpt.environment import Environment
from metagpt.team import Team

# Example configurations for gpt-4-1106-preview, gpt-4-0613 and gpt-3.5-turbo-1106
gpt4t = Config.from_home("gpt-4-1106-preview.yaml")  # Load custom configuration from `~/.metagpt` directory `gpt-4-1106-preview.yaml`
gpt4 = Config.default()  # Use default configuration from `config2.yaml` file (model: "gpt-4-0613")
gpt35 = Config.default()
gpt35.llm.model = "gpt-3.5-turbo-1106"  # Modify model to "gpt-3.5-turbo-1106"

from metagpt.roles import Role
from metagpt.actions import Action

class envir(Environment):
    
    async def run(self, k=1):
        """处理一次所有信息的运行
        Process all Role runs at once
        """
        for _ in range(k):
            futures = []
            for role in self.roles.values():
                print('*#'*20,':',role.profile,'*#'*20)
                future = role.run()
                futures.append(future)

            await asyncio.gather(*futures)
            logger.debug(f"is idle: {self.is_idle}")

class Act(Action):
    async def _aask(self, prompt: str, system_msgs: Optional[list[str]] = None) -> str:
        """Append default prefix"""
        print("This is the prompt: ", prompt)
        return await self.llm.aask(prompt, system_msgs)
    
    async def run(self, *kwargs) -> Message:
        """Run action"""
        # print("This is the instruction: ", **kwar gs)
        return await self._aask(*kwargs)
    
# Create three Actions: a1, a2, and a3. Assign the configuration of gpt4t to a1.
a1 = Act(config=gpt4t, name="say1", instruction="Say your opinion with emotion and don't repeat it")
a2 = Act(name="say2", instruction="Say your opinion with emotion and don't repeat it")
a3 = Act(name="Vote", instruction="Vote for the candidate, and say why you vote for him/her")


class role(Role):
    profile: str = "Role"
    def __init__(self,actions,**data):
        super().__init__(**data)
        self.set_actions(actions=actions)
    async def _act(self):
        logger.info(f"{self._setting}: to do {self.rc.todo}({self.rc.todo.name})")
        print('#'*20)
        todo = self.rc.todo
        print('*'*20)
        print(len(self.rc.memory.get()))
        for i,x in enumerate(self.rc.memory.get()):
            print(i,'\t',x)
        # print("ToDo:",todo)
        print('*'*20)
        msg = self.rc.memory.get()[-1]
        print('-'*20)
        print("Message:",msg)
        print('-'*20)
        instruction = msg.content
        code_text = await todo.run(instruction)
        # print("Code Text:",code_text,'*'*20,code_text.content)
        msg = Message(content=code_text, role=self.profile, cause_by=todo)
        # print(msg)
        print('#'*20)
        return msg
    

# Create three Roles: A, B, and C. Representing "Democratic candidate," "Republican candidate," and "Voter" respectively.
# Although A is configured with gpt4 in Role config, it will use the configuration with model gpt4 for a1 due to the Action config setting.
A = role(name="A", profile="Democratic candidate", goal="Win the election", actions=[a1], watch=[a2], config=gpt4)
# Since B is configured with gpt35 in Role config, and a2 has no Action config, both B and a2 will use Role config, i.e., the configuration with model gpt35.
B = role(name="B", profile="Republican candidate", goal="Win the election", actions=[a2], watch=[a1], config=gpt4)
# Since C has no config set, and a3 also has no config set, both C and a3 will use the Global config, i.e., the configuration with model gpt4.
C = role(name="C", profile="Voter", goal="Vote for the candidate", actions=[a3], watch=[a2])





async def main():
    # Create an environment described as "US election live broadcast"
    # Run the team, and you should observe collaboration between them
    env = envir(desc="US election live broadcast")
    team = Team(investment=10.0, env=env, roles=[A, B, C])
    await team.run(idea="Topic: climate change. Under 80 words per message.", send_to="A", n_round=3)
    print("Team run completed")
    print(env.history)
    
asyncio.run(main())
# await team.run(idea="Topic: climate change. Under 80 words per message.", send_to="A", n_round=3) # If running in Jupyter Notebook, use this line of code