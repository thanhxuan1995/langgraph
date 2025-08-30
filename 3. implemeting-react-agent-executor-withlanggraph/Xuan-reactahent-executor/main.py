from dotenv import load_dotenv
load_dotenv()
import os
from langchain import hub
from langchain_openai.chat_models import ChatOpenAI
from langchain_core.prompts import PromptTemplate
from langchain_core.tools import tool
from langchain_community.tools.tavily_search import TavilySearchResults
from langchain.agents import create_react_agent


react_prompt : PromptTemplate = hub.pull("hwchase17/react")

@tool
def triple(num: float) -> float:
    """
    :param num: a number to triple
    :return: the number tripled -> multiplied by 3
    """
    return 3* float(num)
tool = [TavilySearchResults(max_results=1), triple] ## to make sure it return max 1 result.
llm = ChatOpenAI(model = "gpt-4-turbo-preview")
react_agent_runnable = create_react_agent(llm = llm, tools= tool, prompt= react_prompt)



if __name__ == "__main__":
    print(os.environ['LANGCHAIN_PROJECT'])
