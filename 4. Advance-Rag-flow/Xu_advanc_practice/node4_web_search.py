from state_variable_control import StateInput
from langchain_tavily import TavilySearch
from dotenv import load_dotenv
from langchain.schema import Document

load_dotenv()
web_search_tool = TavilySearch(max_results=5)


def web_search(state: StateInput):
    # Get existing documents if any, else initialize as empty list
    documents = state.get("document", [])
    
    tavily_results = web_search_tool.invoke(state["question"])["results"]
    joined_tavily_result = "\n".join(
        [tavily_result["content"] for tavily_result in tavily_results]
    )
    web_search = Document(joined_tavily_result)
    # Append new document
    documents.append(web_search)
    state["document"] = documents
    return state

if __name__ == "__main__":
    question = "What is Engineer prompt"
    print(web_search(state={"question" : question}))