"""Answer lending-policy questions from the demo policy, naming the sections used.

Retrieval is LangChain TF-IDF. The answer is written by a Groq model when
GROQ_API_KEY is set; without a key the matching sections are returned as they are.

Evaluate retrieval:  python src/policy_assistant.py
"""
import json
import os

from langchain_community.retrievers import TFIDFRetriever
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

from config import ROOT_DIR

POLICY_DIR = ROOT_DIR / "data" / "policy"
MODEL_NAME = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")

PROMPT = ChatPromptTemplate.from_messages([
    ("system", "Answer only from the policy sections below. Name the section you used "
               "in square brackets. If they do not answer the question, say so.\n\n{context}"),
    ("human", "{question}"),
])


def load_sections():
    text = (POLICY_DIR / "demo_lending_policy.md").read_text()
    sections = []
    for block in text.split("\n## ")[1:]:
        title, body = block.split("\n", 1)
        sections.append(Document(page_content=f"{title}\n{body.strip()}",
                                 metadata={"section": title}))
    return sections


RETRIEVER = TFIDFRetriever.from_documents(
    load_sections(), k=3, tfidf_params={"stop_words": "english", "ngram_range": (1, 2)})


def default_llm():
    if not os.getenv("GROQ_API_KEY"):
        return None
    from langchain_groq import ChatGroq
    return ChatGroq(model=MODEL_NAME, temperature=0, timeout=30)


def ask(question, llm=None):
    documents = RETRIEVER.invoke(question)
    sources = [{"section": d.metadata["section"], "text": d.page_content} for d in documents]
    llm = llm or default_llm()
    answer = None
    if llm is not None:
        context = "\n\n".join(d.page_content for d in documents)
        answer = (PROMPT | llm | StrOutputParser()).invoke(
            {"context": context, "question": question})
    return {"answer": answer, "sources": sources}


def evaluate():
    questions = json.loads((POLICY_DIR / "questions.json").read_text())
    found = [[d.metadata["section"] for d in RETRIEVER.invoke(q)] for q, _ in questions]
    top1 = sum(f[:1] == [want] for f, (_, want) in zip(found, questions))
    top3 = sum(want in f for f, (_, want) in zip(found, questions))
    return {"questions": len(questions), "top1": top1, "top3": top3}


if __name__ == "__main__":
    print(evaluate())
