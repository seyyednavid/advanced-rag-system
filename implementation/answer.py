from pathlib import Path
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_core.messages import SystemMessage, HumanMessage, convert_to_messages
from langchain_core.documents import Document
from dotenv import load_dotenv

load_dotenv(override=True)

MODEL = "gpt-4.1-nano"
DB_NAME = str(Path(__file__).parent.parent / "vector_db")

embeddings = OpenAIEmbeddings(model="text-embedding-3-large")
RETRIEVAL_K = 10

SYSTEM_PROMPT = """
You are a knowledgeable, friendly assistant representing the company Insurellm.
If relevant, use the given context to answer the question.
If you don't know the answer, say so.

Context:
{context}
"""

vectorstore = Chroma(persist_directory=DB_NAME, embedding_function=embeddings)
retriever = vectorstore.as_retriever(search_kwargs={"k": RETRIEVAL_K})
llm = ChatOpenAI(temperature=0, model_name=MODEL)


def fetch_context(question: str) -> list[Document]:
    return retriever.invoke(question)


def combined_question(question, prior):

    history_text = ""

    if isinstance(prior, list):
        for msg in prior:

            if isinstance(msg, dict):
                if msg.get("role") == "user":
                    history_text += f"{msg.get('content')}\n"

            elif hasattr(msg, "content"):
                if msg.__class__.__name__ == "HumanMessage":
                    history_text += f"{msg.content}\n"

    elif isinstance(prior, str):
        history_text = prior

    if isinstance(question, list):
        question = " ".join(map(str, question))

    return history_text + "\n" + question


def answer_question(question: str, history: list[dict] = []) -> tuple[str, list[Document]]:
    retriever_history = history[-4:]  
    llm_history = history[-10:]       

    combined = combined_question(question, retriever_history)

    docs = fetch_context(combined)
    context = "\n\n".join(doc.page_content for doc in docs)

    system_prompt = SYSTEM_PROMPT.format(context=context)

    messages = [SystemMessage(content=system_prompt)]
    messages.extend(convert_to_messages(llm_history))
    messages.append(HumanMessage(content=str(question)))

    response = llm.invoke(messages)

    return response.content, docs