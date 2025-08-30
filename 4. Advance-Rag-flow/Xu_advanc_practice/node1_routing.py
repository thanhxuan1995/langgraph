### https://github.com/emarco177/langgraph-course/blob/project/agentic-rag/graph/chains/router.py
from dotenv import load_dotenv
from typing import Literal
from pydantic import Field
import os
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate

load_dotenv()

class OutputFormat:
    '''Route a user query to the most relevant datasource.'''
    datasource : Literal["vectorstore", "websearch"] = Field(description='''given a user query quesion, choose to use vectorstore or websearch''')

llm = ChatGroq(model = os.environ["MODEL"])
system = """You are an expert at routing user question to a vectorstore or web search.
The vectorstore contain the documents related to agent, prompt engineering, and adversal attacks.
Use vectorstore for the question on these topics. For all else, use the web search"""

route_prompt = ChatPromptTemplate.from_messages([
    ("system", system),
    ("human" , "{question}")
])

llm_with_output = llm.with_structured_output(OutputFormat)
router_chain = route_prompt | llm_with_output 

if __name__ == "__main__":
    question = "What is prompt meaning in langchain?"
    print(router_chain.invoke({"question" :question}))