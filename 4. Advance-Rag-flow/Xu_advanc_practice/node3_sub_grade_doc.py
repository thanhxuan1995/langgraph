from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
import os
from dotenv import load_dotenv
from pydantic import Field, BaseModel
from typing import Literal
from node2_doc_retrieve import retriever

class OutputFormat(BaseModel):
    '''Binary score for relevance check on retrieved documents.'''
    binary_score: Literal["yes", "no"] = Field(description="Documents are relevant to the question, 'yes' or 'no'")


system = """You are expert at grade assessing relevence of retrieval documents to a user question.
if the documents contain the keyword(s) or sementic meaning related to the question, grade it as relevant.
Give the binary 'yes' or 'no' score to indicate whether the document related to user question."""
llm = ChatGroq(model = os.environ["MODEL"])
grade_prompt = ChatPromptTemplate.from_messages([
    ("system", system),
    ("human", "The user question is {question}\n\n. the document is {document}")
])
llm_with_outputformat = llm.with_structured_output(OutputFormat)
grade_doc_chain = grade_prompt | llm_with_outputformat

if __name__ == "__main__":
    question = "What is prompt meaning in langchain?"
    document = retriever.invoke(question)
    print(grade_doc_chain.invoke({
        "document" : document,
        "question" : question
    }))
