import operator
from typing import Annotated, Union, TypedDict
from langchain_core.agents import AgentAction, AgentFinish

class AgentState(TypedDict):
    input : str
    agent_outcome = Union[AgentAction, AgentFinish, None] ## It allows a type to be one of several types. Here, 
    #it's used to indicate that the agent_outcome can be one of AgentAction, AgentFinish, or None.
    intermediate_steps: Annotated[list[tuple[AgentAction, str]], operator.add] ## ask langchain to add add metadata to a type hint in Python. 
    #operator.add for combining or aggregating the elements of itermediate_step. 
    # This could imply that you’re interested in combining results or actions from previous steps,
    #  like appending or merging data as the agent progresses through different stages.
