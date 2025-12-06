from agents import Agent, ModelSettings, Runner, function_tool
from agents.extensions.models.litellm_model import LitellmModel
from openai.types.shared import Reasoning
import os

@function_tool
def echo_tool(input: str) -> str:
    return input

@function_tool
def speak_tool(input: str) -> str:
    return input

@function_tool
def final_tool(input: str) -> str:
    return input

model = LitellmModel(
    model="deepseek/deepseek-reasoner",
    api_key=os.getenv("DEEPSEEK_API_KEY")
)

agent = Agent(
    name="Assistant",
    instructions="You are a helpful assistant",
    model=model,
    tools=[echo_tool, speak_tool, final_tool],
    #model_settings=ModelSettings(reasoning=Reasoning(effort="low"))
)

async def main():

    result = Runner.run_streamed(
        agent, """think about life, then use echo_tool and speak_tool
<tool_preambles>
- Always begin by rephrasing the user's goal in a friendly, clear, and concise manner, before calling any tools.
- Then, immediately outline a structured plan detailing each logical step you’ll follow. - As you execute your file edit(s), narrate each step succinctly and sequentially, marking progress clearly. 
- Finish by summarizing completed work distinctly from your upfront plan.
</tool_preambles>"""
    )

    async for event in result.stream_events():
         print(".", end="", flush=True)

    print("--------------------------------")
    print(f"\nResult: {result.final_output}")
    print(f"\nResult: {result.to_input_list()}")

import asyncio
if __name__ == "__main__":
    asyncio.run(main())


# 2025/12/6 error
# litellm.llms.openai.common_utils.OpenAIError: {"error":{"message":"Missing `reasoning_content` field in the assistant message at 
# message index 2. For more information, please refer to https://api-docs.deepseek.com/guides/thinking_mode#tool-calls","type":"invalid_request_error","param":null,"code":"invalid_request_error"}}