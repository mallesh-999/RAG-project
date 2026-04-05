import os, tempfile
from pathlib import Path
import streamlit as st
import pinecone

from langchain.chains import ConversationalRetrievalChain
from langchain.embeddings.openai import OpenAIEmbeddings
from langchain.vectorstores import Chroma, Pinecone
from langchain.llms.openai import OpenAIChat
from langchain.document_loaders import DirectoryLoader
from langchain.text_splitter import CharacterTextSplitter

# -------- SESSION INIT --------
if "retriever" not in st.session_state:
    st.session_state.retriever = None

if "messages" not in st.session_state:
    st.session_state.messages = []

# -------- PATHS --------
TMP_DIR = Path(__file__).resolve().parent.joinpath('data', 'tmp')
LOCAL_VECTOR_STORE_DIR = Path(__file__).resolve().parent.joinpath('data', 'vector_store')

TMP_DIR.mkdir(parents=True, exist_ok=True)
LOCAL_VECTOR_STORE_DIR.mkdir(parents=True, exist_ok=True)

# -------- UI --------
st.set_page_config(page_title="RAG")
st.title("RAG Chatbot")

# -------- LOAD + SPLIT --------
def load_documents():
    loader = DirectoryLoader(TMP_DIR.as_posix(), glob='**/*.pdf')
    return loader.load()

def split_documents(documents):
    splitter = CharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
    return splitter.split_documents(documents)

# -------- VECTOR DB --------
def embeddings_on_local_vectordb(texts):
    vectordb = Chroma.from_documents(
        texts,
        embedding=OpenAIEmbeddings(openai_api_key=st.session_state.openai_api_key),
        persist_directory=LOCAL_VECTOR_STORE_DIR.as_posix()
    )
    vectordb.persist()
    return vectordb.as_retriever(search_kwargs={'k': 5})

def embeddings_on_pinecone(texts):
    pinecone.init(
        api_key=st.session_state.pinecone_api_key,
        environment=st.session_state.pinecone_environment
    )

    embeddings = OpenAIEmbeddings(openai_api_key=st.session_state.openai_api_key)

    vectordb = Pinecone.from_documents(
        texts,
        embeddings,
        index_name=st.session_state.pinecone_index_name
    )

    return vectordb.as_retriever()

# -------- QUERY --------
def query_llm(query):
    qa_chain = ConversationalRetrievalChain.from_llm(
        llm=OpenAIChat(openai_api_key=st.session_state.openai_api_key),
        retriever=st.session_state.retriever,
        return_source_documents=False
    )

    result = qa_chain({
        'question': query,
        'chat_history': st.session_state.messages
    })

    answer = result['answer']
    st.session_state.messages.append((query, answer))
    return answer

# -------- INPUT --------
def input_fields():
    with st.sidebar:

        st.session_state.openai_api_key = st.secrets.get("openai_api_key", "")

        st.session_state.pinecone_api_key = st.secrets.get("pinecone_api_key", "")

        st.session_state.pinecone_environment = st.secrets.get("pinecone_environment", "")

        st.session_state.pinecone_index_name = st.secrets.get("pinecone_index_name", "")

        st.session_state.pinecone_db = st.toggle("Use Pinecone")

    st.session_state.source_docs = st.file_uploader(
        "Upload PDFs",
        type="pdf",
        accept_multiple_files=True
    )

# -------- PROCESS --------
def process_documents():
    if not st.session_state.source_docs:
        st.warning("Upload PDF first")
        return

    try:
        for file in st.session_state.source_docs:
            with tempfile.NamedTemporaryFile(delete=False, dir=TMP_DIR, suffix=".pdf") as tmp:
                tmp.write(file.read())

        documents = load_documents()

        # clean temp
        for f in TMP_DIR.iterdir():
            f.unlink()

        texts = split_documents(documents)

        if st.session_state.pinecone_db:
            st.session_state.retriever = embeddings_on_pinecone(texts)
        else:
            st.session_state.retriever = embeddings_on_local_vectordb(texts)

        st.success("Documents processed successfully!")

    except Exception as e:
        st.error(f"Error: {e}")

# -------- MAIN --------
def boot():
    input_fields()

    st.button("Process Documents", on_click=process_documents)

    # chat history
    for msg in st.session_state.messages:
        st.chat_message("human").write(msg[0])
        st.chat_message("ai").write(msg[1])

    # chat input
    if query := st.chat_input():

        if st.session_state.retriever is None:
            st.error("Upload and process documents first.")
            return

        st.chat_message("human").write(query)
        response = query_llm(query)
        st.chat_message("ai").write(response)

if __name__ == "__main__":
    boot()