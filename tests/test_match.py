import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from types import SimpleNamespace

import pytest

from match import REVIEW_FORMAT, ReviewFailed, claude_reviewer, find_skills, rank_postings, review_top


@pytest.fixture(scope="module")
def material(sample):
    read = lambda name: json.loads((sample / name).read_text(encoding="utf-8"))  # noqa: E731
    return read("candidate.json"), read("postings.json")


def test_skills_are_whole_words():
    assert find_skills("Uses R, SQL and Power BI") == {"R", "SQL", "Power BI"}
    assert find_skills("JavaScript for our R&D team") == {"JavaScript"}


def test_related_jobs_rank_above_unrelated_ones(material):
    ranked = rank_postings(*material)
    assert set(ranked.head(20)["title"]) <= {"Healthcare Data Analyst", "Data Scientist", "Business Intelligence Developer"}
    unrelated = ranked[ranked["title"].isin(["Registered Nurse", "Mechanical Engineer"])]
    assert unrelated["similarity"].max() < ranked.head(20)["similarity"].min()


def test_missing_skills_are_listed(material):
    candidate, _ = material
    posting = [{"id": "P1", "employer": "DEMO", "title": "Analyst", "text": "Needs SQL, Snowflake and HIPAA."}]
    assert rank_postings(candidate, posting).loc[0, "missing_skills"] == ["HIPAA", "Snowflake"]


def test_only_the_top_postings_reach_the_model(material):
    candidate, postings = material
    prompts = []

    def ask(prompt):
        prompts.append(prompt)
        return {"fit": len(prompts), "why": "Because.", "gaps": []}

    reviewed = review_top(candidate, rank_postings(candidate, postings), ask, top=20)
    assert len(prompts) == 20
    assert reviewed["fit"].tolist() == list(range(20, 0, -1))


def test_one_bad_answer_does_not_stop_the_rest(material):
    candidate, postings = material
    answers = iter([{"fit": 80, "why": "Good.", "gaps": []}, {"why": "No score."}, {"fit": 900, "why": "", "gaps": []}])
    reviewed = review_top(candidate, rank_postings(candidate, postings), lambda _: next(answers), top=3)
    assert reviewed["fit"].notna().sum() == 1
    assert (reviewed["problem"] != "").sum() == 2


def test_an_answer_that_was_cut_off_is_refused():
    reply = SimpleNamespace(stop_reason="max_tokens", content=[SimpleNamespace(type="text", text='{"fit": 5')])
    client = SimpleNamespace(messages=SimpleNamespace(create=lambda **_: reply))
    with pytest.raises(ReviewFailed, match="max_tokens"):
        claude_reviewer(client)("anything")


def test_the_real_library_sends_the_right_request():
    """Uses the Anthropic library itself, pointed at a small server on this computer."""
    anthropic = pytest.importorskip("anthropic")
    sent = {}
    answer = {"fit": 72, "why": "Strong claims background.", "gaps": ["HIPAA"]}
    reply = {
        "id": "msg_1", "type": "message", "role": "assistant", "model": "test-model",
        "content": [{"type": "text", "text": json.dumps(answer)}],
        "stop_reason": "end_turn", "stop_sequence": None, "usage": {"input_tokens": 1, "output_tokens": 1},
    }  # fmt: skip

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            sent.update(json.loads(self.rfile.read(int(self.headers["Content-Length"]))), path=self.path)
            body = json.dumps(reply).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *_):
            pass

    with HTTPServer(("127.0.0.1", 0), Handler) as server:
        threading.Thread(target=server.serve_forever, daemon=True).start()
        address = f"http://127.0.0.1:{server.server_port}"
        client = anthropic.Anthropic(api_key="not-a-real-key", base_url=address, max_retries=0)
        result = claude_reviewer(client, model="test-model")("Hello")
        server.shutdown()

    assert result == answer
    assert sent["path"] == "/v1/messages"
    assert sent["model"] == "test-model"
    assert sent["messages"] == [{"role": "user", "content": "Hello"}]
    assert sent["output_config"]["format"] == {"type": "json_schema", "schema": REVIEW_FORMAT}
