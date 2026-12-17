"""Compare ds4-server traces with mistral-common 2.0.0rc1. Pass a v15 tekken.json."""

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

from mistral_common.protocol.instruct.request import ChatCompletionRequest
from mistral_common.tokens.tokenizers.base import SpecialTokenPolicy
from mistral_common.tokens.tokenizers.mistral import MistralTokenizer

from test_mistral5_parity import CONVERTER, DS4_SERVER_BIN, _free_port, _http_json


def cases():
    user = dict(role="user", content="hi")
    system = dict(role="system", content="sys")
    assistant = dict(role="assistant", content=" OK ")
    for effort in (None, "none", "low", "medium", "high", "max"):
        yield dict(messages=[user]), effort
    yield dict(messages=[system, system, user, system, user]), None
    yield dict(messages=[user, user, assistant, assistant, user]), None
    yield dict(messages=[dict(role="user", content="Olá, 東京!\n\t"), assistant, user]), "max"
    tools = [dict(type="function", function=dict(parameters={"type": "object"}, strict=True, name="f"))]
    call = dict(id="abcdefghi", type="function", function=dict(name="f", arguments="broken {"))
    result = dict(role="tool", tool_call_id=call["id"], content="ok")
    thinking = [dict(type="thinking", thinking="hmm"), dict(type="text", text="yes")]
    yield dict(messages=[user, dict(role="assistant", content=thinking, tool_calls=[call]), result], tools=tools), None
    second = dict(call, id="jklmnopqr")
    second_result = dict(result, tool_call_id=second["id"], content="second")
    first = dict(call, function=dict(name="f", arguments='{"city":"París","n":[1,true]}'))
    parallel = dict(role="assistant", tool_calls=[first, second])
    yield dict(messages=[user, parallel, second_result, result], tools=tools), None
    escapes = '雪\b\f\n\r\t\x01\\"/'
    schema = dict(type="object", properties={"p": {"enum": [escapes, "é", None]}}, required=["p"])
    other = dict(name="g", description=escapes, parameters=schema)
    both = tools + [dict(type="function", function=other)]
    args = json.dumps(dict(p=escapes, n=[1e-5, 1.0, 1e12, False]))
    escaped = dict(call, function=dict(name="g", arguments=args))
    turn = dict(role="assistant", content="checking", tool_calls=[escaped])
    yield dict(messages=[system, user, turn, result, assistant, user], tools=both), "low"
    yield dict(messages=[user, dict(role="assistant", content=thinking), user], tools=both), "none"


def main(tekken):
    tok = MistralTokenizer.from_file(tekken)
    with tempfile.TemporaryDirectory() as tmp:
        model = Path(tmp) / "mini.gguf"
        trace = Path(tmp) / "trace"
        subprocess.run([sys.executable, CONVERTER, "--synthetic-mini", "--out", model, "--quant", "f32"], check=True)
        port = _free_port()
        base = f"http://127.0.0.1:{port}/v1"
        proc = subprocess.Popen([DS4_SERVER_BIN, "--cpu", "-m", model, "--ctx", "1024", "--trace", trace,
                                 "--host", "127.0.0.1", "--port", str(port)],
                                env=dict(os.environ, DS4_LOCK_FILE=f"{tmp}/ds4.lock"))
        try:
            for _ in range(100):
                try:
                    _http_json(base + "/models")
                    break
                except OSError:
                    if proc.poll() is not None:
                        raise
                    time.sleep(0.1)
            for n, (body, effort) in enumerate(cases(), 1):
                reference = dict(body)
                if effort:
                    reference["reasoning_effort"] = {"none": "low", "medium": "high"}.get(effort, effort)
                    body["reasoning_effort"] = effort
                tokens = tok.encode_chat_completion(ChatCompletionRequest(**reference)).tokens
                expected = tok.instruct_tokenizer.tokenizer.decode(tokens, special_token_policy=SpecialTokenPolicy.KEEP)
                if effort != "none":
                    expected += "[THINK]"
                _http_json(base + "/chat/completions", dict(body, model="mistral-5-mini", max_tokens=1, temperature=0))
                prompts = trace.read_bytes().split(b"\n--- rendered prompt ---\n")
                assert len(prompts) == n + 1
                actual = prompts[-1].split(b"\n\n--- generated text ---\n", 1)[0]
                assert actual == expected.encode(), (n, actual, expected)
            print(f"[PASS] {n} Mistral 5 prompts match mistral-common v15")
        finally:
            proc.terminate()
            proc.wait(timeout=10)


if __name__ == "__main__":
    main(sys.argv[1])
