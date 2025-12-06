from agents import Agent, ModelSettings, Runner, function_tool
from agents.extensions.models.litellm_model import LitellmModel
from openai.types.shared import Reasoning


@function_tool
def echo_tool(input: str) -> str:
    print("called echo_tool")
    return input

@function_tool
def speak_tool(input: str) -> str:
    print("called speak_tool")
    return input

@function_tool
def final_tool(input: str) -> str:
    print("called final_tool")
    return input

openai_agent = Agent(
    name="Assistant",
    instructions="You are a helpful assistant",
    model="gpt-5-mini",
    tools=[echo_tool, speak_tool, final_tool],
    model_settings=ModelSettings(reasoning=Reasoning(effort="low"))
)

claude_model = LitellmModel(
    model="anthropic/claude-sonnet-4-5-20250929"
)
claude_agent = Agent(
    name="Assistant",
    instructions="You are a helpful assistant",
    model=claude_model,
    tools=[echo_tool, speak_tool, final_tool],
    model_settings=ModelSettings(reasoning=Reasoning(effort="low"))
)

async def main():

    print("================================================ Turn 1: Claude")
    result = Runner.run_streamed(
        claude_agent, "think about life, then use echo_tool"
    )

    async for event in result.stream_events():
        print(".", end="", flush=True)

    print(result.final_output)
    print("---------------------------")
    messages = result.to_input_list()
    print(messages)


    print("================================================ Turn 2: OpenAI")


    messages.append( { "role": "user", "content": "summarize the above content, then use speak_tool"})

    result = Runner.run_streamed(
        openai_agent, messages
    )

    async for event in result.stream_events():
         print(".", end="", flush=True)

    print(result.final_output)
    print("---------------------------")
    messages = result.to_input_list()
    print(messages)

    print("================================================ Turn 3: Claude")


    messages.append( { "role": "user", "content": "call final_tool"})

    result = Runner.run_streamed(
        claude_agent, messages
    )

    async for event in result.stream_events():
         print(".", end="", flush=True)

    print(result.final_output)
    print("---------------------------")
    messages = result.to_input_list()
    print(messages)


import asyncio
if __name__ == "__main__":
    asyncio.run(main())

