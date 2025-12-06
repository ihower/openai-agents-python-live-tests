from agents import Agent, ModelSettings, Runner, function_tool,  set_default_openai_api
from agents.extensions.models.litellm_model import LitellmModel
from openai.types.shared import Reasoning

from openai import AsyncOpenAI
import os

@function_tool
def echo_tool(input: str) -> str:
    print("called echo_tool !!!")
    return input


agent = Agent(
    name="Assistant",
    instructions="You are a helpful assistant",
    model="gpt-5-mini",
    tools=[echo_tool],
    model_settings=ModelSettings(reasoning=Reasoning(effort="low"))
)
result = Runner.run_sync(
    agent, "Can you use the echo_tool to echo the message 'Hello, world!"
)
print(result.final_output)
print("------")
print(result.to_input_list())
