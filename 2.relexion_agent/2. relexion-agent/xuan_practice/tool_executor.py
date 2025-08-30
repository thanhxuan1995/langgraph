from dotenv import load_dotenv
load_dotenv()
from typing import List
from langchain_core.messages import ToolMessage, BaseMessage, HumanMessage, AIMessage

from schemas import AnswerQuestion, Reflection
from chains import parser
from langgraph.prebuilt.tool_node import ToolNode


def execute_tool(state: List[BaseMessage]) -> List[ToolMessage]:
    tool_invocation: AIMessage = state[-1]
    #return [ToolMessage(content="Tool executed successfully", tool_call_id="example_tool_call_id")]
    parsed_tool_calls = parser.invoke(tool_invocation)
    ids = []
    tool_invocations = []
    for parser_call in parsed_tool_calls:
        for query in parser_call["args"]["search_quesries"]:
            print("xuan print qury: ", query)
            tool_invocations.append(ToolInvocation(
                tool="tavily_search_results_json",
                tool_input=query,
            ))
            ids.append(parser_call['id'])
    pass

if __name__ == "__main__":
    print("tool execution")
    human_message = HumanMessage(content="Write about AI-power SOC/ autonomous soc problem domain,"
                                 "list startups that do it and raised capital"
                                 )
    answer = AnswerQuestion(
        answer="",
        reflection= Reflection(missing="", superfluous=""),
        search_quesries= [
            'AI-powered SOC startups funding rounds', 
            'Challenges faced by autonomous Security Operations Centers', 
            'Regional presence of AI security startups'
        ],
        id = "call_is6FqKU5m5LXNZzOMUF3gpaV"
    )
    raw_res = execute_tool(
        state=[
            human_message,
            AIMessage(
                content = "",
                tool_calls = [{
                    "name" : AnswerQuestion.__name__,
                    "args" : answer.dict(),
                    "id" : "call_is6FqKU5m5LXNZzOMUF3gpaV"
                }],
            )
        ]
    )
    print(raw_res)