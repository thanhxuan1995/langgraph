from dotenv import load_dotenv
load_dotenv()
import datetime
from langchain_core.output_parsers.openai_tools import (JsonOutputToolsParser,
                                                        PydanticToolsParser)
from langchain_core.messages import HumanMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_openai import ChatOpenAI

actor_prompt_template = ChatPromptTemplate.from_messages([
    ("system", """you are the expert researcher. Current time: {time}
                    1. {first_instruction}
                    2. Reflect and critique your answer. Be serverse to maximize the improvement.
                    3. recommend search queries to research infomation and improve your answers."""
     ),
    MessagesPlaceholder(variable_name= "messages")
]).partial(time = lambda: datetime.datetime.now().isoformat())
