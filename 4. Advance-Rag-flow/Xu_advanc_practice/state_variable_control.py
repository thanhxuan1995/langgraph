from pydantic import Field
from typing import TypedDict, List, Any, Literal

class StateInput(TypedDict, total=False):  ## total = false mean make files optional.
    '''Control the state varibale'''
    question: str = Field(description='question input from user')
    datasource : Literal["vectorstore", "websearch"] = Field(description='''given a user query quesion, choose to use vectorstore or websearch''')
    document: List[Any] = Field(description='list of relevence document to the question')
    web_search: str = Field(description='the relevence of retrieval document with user question')
    generation : str = Field(description='The context after generation from user question and list of documents relevence')