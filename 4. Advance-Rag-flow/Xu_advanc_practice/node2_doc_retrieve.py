### loading the document base on the url
from langchain_community.document_loaders import WebBaseLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_openai.embeddings import OpenAIEmbeddings

urls = [
    "https://lilianweng.github.io/posts/2023-06-23-agent/",
    "https://lilianweng.github.io/posts/2023-03-15-prompt-engineering/",
    "https://lilianweng.github.io/posts/2023-10-25-adv-attack-llm/",
]
## loading document
docs = [WebBaseLoader(url).load() for url in urls]
doc_list = [item for sublist in docs for item in sublist]
## split document
text_splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(chunk_size = 250, chunk_overlap = 20)
doc_splits = text_splitter.split_documents(doc_list)

## store vector:
# vector_store = Chroma.from_documents(doc_splits,
#                                      embedding= OpenAIEmbeddings(),
#                                      persist_directory='./.chroma',
#                                      collection_name= 'rag-chroma')

retriever = Chroma(collection_name='rag-chroma',
                   embedding_function= OpenAIEmbeddings(),
                   persist_directory='./.chroma').as_retriever()


if __name__ == "__main__":
    question = "What is the prompt engineering work?"
    print(retriever.invoke(question))