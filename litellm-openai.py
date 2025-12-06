from agents import Agent, ModelSettings, Runner, function_tool
from agents.extensions.models.litellm_model import LitellmModel
from openai.types.shared import Reasoning


model = LitellmModel(
    model="openai/gpt-5-mini"
)
agent = Agent(
    name="Assistant",
    instructions="You are a helpful assistant",
    model=model,
  #  model_settings=ModelSettings(reasoning=Reasoning(effort="low", summary="auto")) # summary 似乎只是針對 openai 有作用 https://github.com/BerriAI/litellm/issues/17428
)
print("================================================ Turn 1")
result = Runner.run_sync(
    agent, "think about life, then use echo_tool"
)
print(result.final_output)
print("----------")
print(result.to_input_list())
