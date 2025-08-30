from node1_routing import router_chain
from state_variable_control import StateInput
from node2_doc_retrieve import retriever
from langgraph.graph import StateGraph, END
from node3_grade_doc import grade_document
from node4_web_search import web_search
from node5_generation import generation
from node6_halucination import haluniation_chain
from node7_check_resolve import answer_grader

WEBSEARCH = 'websearch'
RETRIEVE = "retrieve"
GRADEDOCUMENT = 'gradeDocument'
GENERATION = 'generationNode'


def routeQuestion(state: StateInput):
    # print("---Route Question----")
    source = router_chain.invoke(state)
    if source["datasource"] == WEBSEARCH:
        return WEBSEARCH
    else: 
        return RETRIEVE

#Node1
def doc_retrivel(state: StateInput):
    query = state["question"]
    document = retriever.invoke(query)
    state["document"] = document
    return state

#Node2:
def webSearch(state: StateInput):
    state = web_search(state=state)
    return state

# Node3: Grade document
def gradeDocument(state: StateInput):
    state = grade_document(state=state)
    return state

# Edge condition for node3: 
def decide_to_generate(state: StateInput):
    if state["web_search"]:
        return WEBSEARCH
    else:
        return GENERATION
# Node4: Generation
def generationNode(state: StateInput):
    state = generation(state= state)
    return state

# Edge condition for generation node
def grade_generation_grounded_in_documents_and_question(state: StateInput):
    print("---CHECK HALLUCINATIONS---")
    score = haluniation_chain.invoke(state)
    # print("Xuab print score: ", score)
    # print(score)
    if halucinate_grade := score.binary_score:
        print("---DECISION: GENERATION IS GROUNDED IN DOCUMENTS---")
        print("---GRADE GENERATION vs QUESTION---")
        score = answer_grader.invoke(state)
        if answer_grade := score.binary_score:
            print("---DECISION: GENERATION ADDRESSES QUESTION---")
            return "useful"
        else: 
            print("---DECISION: GENERATION DOES NOT ADDRESS QUESTION---")
            return "not useful"
    else:
        print("---DECISION: GENERATION IS NOT GROUNDED IN DOCUMENTS, RE-TRY---")
        return "not supported"

graph = StateGraph(StateInput)
## Set condition entry point
graph.set_conditional_entry_point(routeQuestion, {WEBSEARCH : WEBSEARCH,
                                                  RETRIEVE : RETRIEVE})
## Add node1: Doc retrieval
graph.add_node(RETRIEVE ,doc_retrivel)
graph.set_entry_point(RETRIEVE)

## Add node2: Ưeb search:
graph.add_node(WEBSEARCH, web_search)

## Add node3: gradeDocument and add connection
graph.add_node(GRADEDOCUMENT, gradeDocument)
graph.add_edge(RETRIEVE, GRADEDOCUMENT)
graph.add_conditional_edges(GRADEDOCUMENT, decide_to_generate, {
    WEBSEARCH: WEBSEARCH,
    GENERATION : GENERATION
})

## Add Node4: Generation
graph.add_node(GENERATION, generationNode)
graph.add_edge(GRADEDOCUMENT, GENERATION)
## add edge from websearch to generation
graph.add_edge(WEBSEARCH, GENERATION)

## Add edge condition for gneration node. 
graph.add_conditional_edges(GENERATION, grade_generation_grounded_in_documents_and_question,
                            {"useful" : END,
                             "not useful" : WEBSEARCH,
                             "not supported" : GENERATION})
graph.add_edge(GENERATION, END)

app = graph.compile()
app.get_graph().draw_mermaid_png(output_file_path="graph.png")

if __name__ == "__main__":
    question = "What is prompt meaning in langchain?"
    result = app.invoke({"question" : question})
    print(result["generation"])