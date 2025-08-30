## https://github.com/emarco177/langgraph-course/blob/project/agentic-rag/graph/nodes/grade_documents.py
from node3_sub_grade_doc import grade_doc_chain
from state_variable_control import StateInput

def grade_document(state: StateInput):
    """Determines whether the retrieved documents are relevant to the question
    If any document is not relevant, we will set a flag to run web search

    Args:
        state (dict): The current graph state

    Returns:
        state (dict): Filtered out irrelevant documents and updated web_search state"""
    question = state["question"]
    documents = state["document"]
    filtered_docs = []
    web_search = False
    for d in documents:
        score = grade_doc_chain.invoke({
            "document" : d,
            "question" : question
        })
        # print(score)
        grade = score.binary_score
        if grade.lower() == "yes":
            filtered_docs.append(d)
        else:
            print("there is a doc not relevence")
            web_search = True
            continue
    state["document"] = filtered_docs
    state["web_search"] = web_search
    return state

