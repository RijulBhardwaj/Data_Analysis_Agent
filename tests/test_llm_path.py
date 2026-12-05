from types import SimpleNamespace

import pandas as pd
import pytest

from ask_spreadsheet import analyst
from ask_spreadsheet.llm import LLMClient, LLMError

DF = pd.DataFrame({"region": ["N", "S", "N"], "revenue": [10, 20, 30]})


class FakeAnthropic:
    def __init__(self, replies):
        self.replies, self.calls = list(replies), []
        self.messages = SimpleNamespace(create=self._create)

    def _create(self, **kw):
        self.calls.append(kw)
        return SimpleNamespace(content=[SimpleNamespace(text=self.replies.pop(0))])


class FakeOpenAI:
    def __init__(self, replies):
        self.replies, self.calls = list(replies), []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kw):
        self.calls.append(kw)
        msg = SimpleNamespace(content=self.replies.pop(0))
        return SimpleNamespace(choices=[SimpleNamespace(message=msg)])


GOOD = "```python\nresult = df.groupby('region', as_index=False)['revenue'].sum()\nfig = px.bar(result, x='region', y='revenue')\n```"


def test_ask_success_anthropic():
    fake = FakeAnthropic([GOOD, "North brings in 40 and South 20."])
    out = analyst.ask(DF, "revenue by region?", LLMClient("Anthropic", "k", client=fake))
    assert out.error == "" and "North" in out.answer
    assert out.result.table["revenue"].tolist() == [40, 20] and out.result.fig is not None
    assert (
        fake.calls[0]["model"] == "claude-sonnet-5-5" and "revenue" in fake.calls[0]["messages"][0]["content"]
    )


def test_ask_openai_and_retry_after_blocked_code():
    fake = FakeOpenAI(["```python\nimport os\nresult = 1\n```", GOOD, "ok"])
    out = analyst.ask(DF, "q", LLMClient("OpenAI", "k", client=fake))
    assert out.error == "" and out.result is not None
    assert "not allowed" in fake.calls[1]["messages"][-1]["content"]  # error fed back


def test_ask_gives_up_after_two_blocked_attempts():
    bad = "```python\nopen('x')\n```"
    out = analyst.ask(DF, "q", LLMClient("Anthropic", "k", client=FakeAnthropic([bad, bad])))
    assert out.result is None and "not allowed" in out.error


def test_provider_error_is_readable():
    class Boom:
        messages = SimpleNamespace(create=lambda **k: (_ for _ in ()).throw(RuntimeError("401 bad key")))

    out = analyst.ask(DF, "q", LLMClient("Anthropic", "k", client=Boom()))
    assert "request failed" in out.error


def test_no_key_raises():
    with pytest.raises(LLMError):
        LLMClient("Anthropic", "")


def test_suggestions_parse_and_fallback():
    llm = LLMClient("Anthropic", "k", client=FakeAnthropic(['Sure: ["Q1?", "Q2?"]']))
    assert analyst.suggest_questions(DF, llm) == ["Q1?", "Q2?"]
    llm2 = LLMClient("Anthropic", "k", client=FakeAnthropic(["garbage"]))
    assert analyst.suggest_questions(DF, llm2)
    assert analyst.heuristic_questions(DF)


def test_extract_code():
    assert analyst.extract_code("hi ```python\nx=1\n``` bye") == "x=1"


def test_model_not_found_message():
    class NotFoundError(Exception):
        status_code = 404

    def boom(**kw):
        raise NotFoundError("model: nope")

    fake = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=boom)))
    with pytest.raises(
        LLMError, match=r"Model 'nope-1' is not available to your OpenAI key. Try one of: gpt-6-luna"
    ):
        LLMClient("OpenAI", "k", model="nope-1", client=fake).complete(
            "s", [{"role": "user", "content": "x"}]
        )
    fake2 = SimpleNamespace(messages=SimpleNamespace(create=boom))
    with pytest.raises(LLMError, match="not available to your Anthropic key"):
        LLMClient("Anthropic", "k", model="x", client=fake2).complete("s", [{"role": "user", "content": "x"}])


def test_heuristics_treat_ids_as_dimensions():
    df = pd.DataFrame(
        {
            "order_id": range(1, 31),
            "customerid": range(100, 130),
            "region": ["N", "S"] * 15,
            "revenue": [float(i) for i in range(30)],
            "row_no": range(30),
        }
    )
    qs = " ".join(analyst.heuristic_questions(df))
    assert "order_id" not in qs and "customerid" not in qs and "row_no" not in qs and "revenue" in qs
    assert analyst.is_id_like(df["order_id"]) and not analyst.is_id_like(df["revenue"])


def test_paid_stays_a_measure_and_id_names():
    df = pd.DataFrame({"paid": [1.5, 2.5, 1.5], "amount_paid": [1, 1, 2], "avoid": [3, 3, 4]})
    assert not any(analyst.is_id_like(df[c]) for c in df)
    for name in ["id", "ID", "order_id", "Order ID", "order-id", "customerId", "customerID"]:
        assert analyst.is_id_like(pd.Series([1.0, 1.0], name=name)), name
