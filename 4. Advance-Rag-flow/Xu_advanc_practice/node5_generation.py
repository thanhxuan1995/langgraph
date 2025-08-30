from langchain_groq import ChatGroq
from state_variable_control import StateInput
import os
from dotenv import load_dotenv
from langchain import hub
from langchain_core.output_parsers import StrOutputParser

load_dotenv()

def generation(state: StateInput):
    llm = ChatGroq(model = os.environ["MODEL"])
    prompt = hub.pull("rlm/rag-prompt")
    context = state["document"]
    question = state["question"]
    gent_chain = prompt | llm | StrOutputParser()
    state["generation"] = gent_chain.invoke({
        "context" : context,
        "question" : question
    })
    return state