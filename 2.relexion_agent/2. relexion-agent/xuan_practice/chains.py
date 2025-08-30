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

#2. Define the schemas for input and output: innoput: answer, reflection;  + output: search_queries.
from schemas import AnswerQuestion

llm = ChatOpenAI(model = "gpt-4-turbo-preview")
parser = JsonOutputToolsParser(return_id= True) ## return as dict
parser_pydantic = PydanticToolsParser(tools=[AnswerQuestion])

#3. prepare prompt before send to LLM

first_response_prompt_template = actor_prompt_template.partial(
    first_instruction = "provide detail ~250 words answer"
)
first_response_chain = first_response_prompt_template | llm.bind_tools(tools=[AnswerQuestion], tool_choice="AnswerQuestion") ## force llm to use only the qnswer tools which we archived. 

#-------------------------------------------------# sesion 2 revise agents.
#-------------------------------------------------# sesion 2 revise agents. 

#4. define the revise instruction. 
revise_instruction = """revise your previous anwser using the new infomation.
- You should use the previous critique to add important infomation to your answer.
    - You MUST include numerical citation in your revised answer to ensure it can be verified.
    - Add a "References" section to the bottom of your answer (which does not count toward the words limit).
        - [1] https:://example.com
        - [2] https://example.com
- You should use the previous critique of to remove the superfluous information from your answer and make SURE it is not more than 250 words.
    """

from schemas import ReviseAnswer
#5. create new chain
revisor_response_chain = actor_prompt_template.partial(
    first_instruction = revise_instruction
) | llm.bind_tools(tools=[ReviseAnswer], tool_choice="RevisedAnswer")



if __name__ == '__main__':
    human_message = HumanMessage(content="Write about AI-power SOC/ autonomous soc problem domain,"
                                 "list startups that do it and raised capital"
                                 )
    chain = (first_response_prompt_template
             | llm.bind_tools(tools=[AnswerQuestion], tool_choice="AnswerQuestion")
             | parser_pydantic
             )
    res = chain.invoke(input= {"messages" : [human_message]})
    print(res)