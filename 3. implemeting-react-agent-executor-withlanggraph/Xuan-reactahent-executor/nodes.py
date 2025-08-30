from dotenv import load_dotenv
load_dotenv()
from langgraph.prebuilt.chat_agent_executor import create_tool_calling_executor
from langgraph.prebuilt.tool_node import ToolNode

from main import react_agent_runnable, tool, llm
from state import AgentState


## create reasoning node.
def run_agent_reasoning_engine(state: AgentState):
    agent_outcome = react_agent_runnable.invoke(state)
    return {"agent_outcome" : agent_outcome}

## create act node
tool_executor = create_tool_calling_executor(tools= tool, model= llm)

def executor_tool(state: AgentState):
    agent_action = state["agent_outcome"]
    output = tool_executor.invoke(agent_action)
    return {"intermediate_step" : [(agent_action, str(output))]}