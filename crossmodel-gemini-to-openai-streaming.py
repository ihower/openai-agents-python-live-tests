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

gemini_model = LitellmModel(
    model="gemini/gemini-3-pro-preview"
)
gemini_agent = Agent(
    name="GeminiAssistant",
    instructions="You are a helpful assistant",
    model=gemini_model,
    tools=[echo_tool, speak_tool, final_tool],
    model_settings=ModelSettings(reasoning=Reasoning(effort="low"))
)

openai_agent = Agent(
    name="Assistant",
    instructions="You are a helpful assistant",
    model="gpt-5-mini",
    tools=[echo_tool, speak_tool, final_tool],
    model_settings=ModelSettings(reasoning=Reasoning(effort="low"))
)

async def main():

    print("================================================ Turn 1: Gemini")
    result = Runner.run_streamed(
        gemini_agent, "think about life, then use echo_tool"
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

    print("================================================ Turn 3: Gemini")


    messages.append( { "role": "user", "content": "call final_tool"})

    result = Runner.run_streamed(
        gemini_agent, messages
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

