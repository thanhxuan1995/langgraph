from state_variable_control import StateInput
from langchain_groq import ChatGroq
from dotenv import load_dotenv
from pydantic import BaseModel, Field
from langchain_core.prompts import ChatPromptTemplate
import os

load_dotenv()
class Outputparser(BaseModel):
    """Binary score for hallucination present in generation answer."""
    binary_score: bool = Field(
        description="Answer is grounded in the facts, 'True' or 'False'"
    )


llm = ChatGroq(model = os.environ["MODEL"])
system = """You are a grader assessing whether an LLM generation is grounded in / supported by a set of retrieved facts. \n 
    Give a binary score 'True' or 'Fasle'. True' means that the answer is grounded in / supported by the set of facts."""
llm_with_outputstructure = llm.with_structured_output(Outputparser)
prompt = ChatPromptTemplate.from_messages([
    ("system", system),
    ("human", "Set of facts: \n\n {document} \n\n LLM generation: {generation}")
])
haluniation_chain = prompt | llm_with_outputstructure

