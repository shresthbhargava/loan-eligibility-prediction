from langchain_core.language_models.fake_chat_models import FakeListChatModel

from policy_assistant import ask, evaluate


def test_retrieval_does_not_get_worse():
    result = evaluate()
    assert result["top1"] >= 15 and result["top3"] >= 16


def test_without_key_returns_sources_only(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    reply = ask("Can I appeal a rejected application?")
    assert reply["answer"] is None
    assert reply["sources"][0]["section"] == "Rejection and appeal"


def test_answer_comes_from_the_model():
    reply = ask("Can I appeal?", llm=FakeListChatModel(responses=["Yes [Rejection and appeal]"]))
    assert reply["answer"] == "Yes [Rejection and appeal]"
