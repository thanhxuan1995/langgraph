## purpose of schemas is to create the framework for output parser.
from langchain_core.pydantic_v1 import BaseModel, Field
from typing import List


class Reflection(BaseModel):
    missing: str = Field(description="Critique of what is missing.")
    superfluous: str = Field(description="Critique of what is superfluous")

class AnswerQuestion(BaseModel):
    """answer the questions"""
    answer: str = Field(description="~250 words detail answer to the question.")
    reflection: Reflection = Field(description="Your reflection on initial answer")
    search_quesries: List[str] = Field(description="1-3 search queries for the searching improvements to address the critique of your current answer")

#------------------------------------------------------# session 2 revise agent'
class ReviseAnswer(AnswerQuestion):
    """Revise your original answer to your question."""
    references: List[str] = Field(description="Citation motivating your updated answers")