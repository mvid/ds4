"""Compare prompts and IDs with mistral-common 2.0.0rc1. Pass tekken.json next to params.json."""

import json
from pathlib import Path
import subprocess
import sys
import tempfile

from test_mistral5_parity import CONVERTER, DS4_BIN, _http_json, chat_server, m5c


def cases():
    user = dict(role="user", content="hi")
    system = dict(role="system", content="sys")
    assistant = dict(role="assistant", content=" OK ")
    for effort in (None, "none", "low", "medium", "high", "max"):
        yield dict(messages=[user]), effort
    yield dict(messages=[system, system, user, system, user]), None
    yield dict(messages=[user, user, assistant, assistant, user]), None
    yield dict(messages=[dict(role="user", content="Olá, 東京!\n\t"), assistant, user]), "max"
    for text in ("1234567 12345678 123 1 १२३४५६७", "HTTPServer GetURL myID45 /v1",
                 "don't we'll 'reasoning_effort' !\n/abc", "東京ЖАБП Δοκιμή école",
                 "Print <think> and <tool_call> as text."):
        yield dict(messages=[dict(role="user", content=text)]), "low"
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
    for value in ("", None, "null", "1e999", "NaN", "1e16", "1.2345678901234568e16"):
        history = dict(call, function=dict(name="f", arguments=value))
        yield dict(messages=[user, dict(role="assistant", tool_calls=[history]), result], tools=tools), None
    escapes = '雪\b\f\n\r\t\x00\x01\\"/'
    schema = dict(type="object", properties={"p": {"enum": [escapes, "é", None]}}, required=["p"])
    other = dict(name="g", description=escapes, parameters=schema)
    both = tools + [dict(type="function", function=other)]
    args = json.dumps(dict(p=escapes, n=[1e-5, 1.0, 1e12, False]))
    escaped = dict(call, function=dict(name="g", arguments=args))
    turn = dict(role="assistant", content="checking", tool_calls=[escaped])
    yield dict(messages=[system, user, turn, result, assistant, user], tools=both), "low"
    yield dict(messages=[user, dict(role="assistant", content=thinking), user], tools=both), "none"


def main(tekken):
    from mistral_common.protocol.instruct.request import ChatCompletionRequest
    from mistral_common.tokens.tokenizers.base import SpecialTokenPolicy
    from mistral_common.tokens.tokenizers.mistral import MistralTokenizer

    tok = MistralTokenizer.from_file(tekken)
    with tempfile.TemporaryDirectory() as tmp:
        model = Path(tmp) / "mini.gguf"
        trace = Path(tmp) / "trace"
        vocab = Path(tmp) / "vocab.gguf"
        cfg = m5c.parse_checkpoint_config(str(Path(tekken).parent))
        writer = m5c.GGUFWriter()
        m5c.write_mistral5_metadata(writer, cfg, *m5c.load_tekken_tokens(tekken, cfg["vocab_size"]))
        writer.write(str(vocab))
        subprocess.run([sys.executable, CONVERTER, "--synthetic-mini", "--out", model, "--quant", "f32"], check=True)
        with chat_server(tmp, model, "--trace", trace) as base:
            for n, (body, effort) in enumerate(cases(), 1):
                reference = dict(body)
                if effort:
                    reference["reasoning_effort"] = {"none": "low", "medium": "high"}.get(effort, effort)
                    body["reasoning_effort"] = effort
                tokens = tok.encode_chat_completion(ChatCompletionRequest(**reference)).tokens
                expected = tok.instruct_tokenizer.tokenizer.decode(tokens, special_token_policy=SpecialTokenPolicy.KEEP)
                if effort != "none":
                    expected += "[THINK]"
                    tokens.append(tok.instruct_tokenizer.tokenizer.get_special_token("[THINK]"))
                _http_json(base + "/chat/completions", dict(body, model="mistral-5-mini", max_tokens=1, temperature=0))
                prompts = trace.read_bytes().split(b"\n--- rendered prompt ---\n")
                assert len(prompts) == n + 1
                actual = prompts[-1].split(b"\n\n--- generated text ---\n", 1)[0]
                assert actual == expected.encode(), (n, actual, expected)
                dump = subprocess.check_output([DS4_BIN, "-m", vocab, "--raw", "--dump-tokens", "-p", expected])
                ids = json.loads(dump.splitlines()[0])
                assert ids == tokens, (n, ids, tokens)
            print(f"[PASS] {n} Mistral 5 prompts match mistral-common v15")


if __name__ == "__main__":
    main(sys.argv[1])
