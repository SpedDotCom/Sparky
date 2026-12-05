"""A client that leaves while its prompt prefills frees the GPU at the next prompt pass, not after the whole prompt
(ashhart/TensorFold#291: a 79K-token prompt kept one GPU busy 38-46 s after its client had gone)."""

import json
import queue
import socket
import threading
import time
from types import SimpleNamespace

import pytest

from tensorfold.cuda.scheduler import POLL, Scheduler
from tensorfold.cuda.streams import Stream
from tensorfold.server.cancellation import RequestCancelled

pytestmark = pytest.mark.torch

WAIT = 10


def until(predicate, what: str) -> None:
    deadline = time.monotonic() + WAIT
    while not predicate():
        if time.monotonic() > deadline:
            raise AssertionError(f"timed out waiting for {what}")
        time.sleep(0.005)


# -- the Flash Next decoder's prompt passes (host side) -------------------------------------------------------

def _decoder(prompts, comm=None):
    from tensorfold.families.qwen4_exp.cuda.multi import MultiDecoder

    m = object.__new__(MultiDecoder)
    m.w = SimpleNamespace(comm=comm)
    m.filling = [Stream([0] * n, 4, left=threading.Event()) for n in prompts]
    for i, s in enumerate(m.filling):
        s.sid, s.st = i, SimpleNamespace(image_rows=(1,), image_features=object())
    m.fills = {s.sid: [SimpleNamespace(stops=[]), False, 0, None] for s in m.filling}
    m.passed, m.streams, m.held = {}, {}, {}
    m.arrived = lambda: False
    return m


def test_a_lone_prompt_stops_at_the_pass_after_its_client_left():
    m = _decoder([32_000])
    gone, passes = m.filling[0], []

    def one_pass():
        passes.append(1)
        m.fills[gone.sid][2] += 2_048
        if len(passes) == 3:
            gone.left.set()                       # the client leaves while the third pass runs
        if len(passes) == 16:
            m.filling.clear()                     # (the old code: the whole prompt)
        return []

    m._pass = one_pass
    ended = m._fill()
    assert len(passes) == 3
    assert ended == [gone] and gone.done and isinstance(gone.error, RequestCancelled)
    assert m.filling == [] and m.fills == {}
    assert gone.st.image_features is None and gone.st.image_rows == ()


def test_only_the_prompt_whose_client_left_stops_the_others_fill_on():
    m = _decoder([9_000, 3_000, 5_000])
    keep0, gone, keep2 = m.filling
    m.fills[keep2.sid][2] = 1_000
    before = {s.sid: list(m.fills[s.sid]) for s in (keep0, keep2)}
    gone.left.set()
    assert m._drop_gone() == [gone]
    assert m.filling == [keep0, keep2] and not keep0.done and not keep2.done
    assert {s.sid: m.fills[s.sid] for s in (keep0, keep2)} == before
    m.prefill_rows, m.share, m.round_s, m.row_s = 4_096, 0.0, None, None
    pieces = m._pieces()
    assert [(s.sid, a, n) for s, a, n in pieces] == [(2, 1_000, 4_000), (0, 0, 96)]
    assert m._drop_gone() == []


def test_a_waiting_prompt_and_a_prompt_with_no_cancel_hook_are_untouched():
    m = _decoder([4_000])
    m.filling.append(Stream([0] * 100, 4))           # a request with no hook (``left`` None)
    m.filling[-1].sid = 9
    m.fills[9] = [SimpleNamespace(stops=[]), False, 0, None]
    assert m._drop_gone() == [] and len(m.filling) == 2


def test_two_ranks_prefill_to_the_end_as_before():
    """The follower runs the leader's agreed passes, so a one-sided drop would leave it waiting in a collective."""

    m = _decoder([4_000], comm=object())
    m.filling[0].left.set()
    assert m._drop_gone() == [] and m.filling


def test_round_drops_a_gone_prompt_before_its_pass(monkeypatch):
    """With streams decoding (the pass rides the round), the round drops the prompt before staging anything."""

    from tensorfold.families.qwen4_exp.cuda import multi

    m = _decoder([20_000, 6_000])
    gone, other = m.filling
    live = Stream([1], 8)
    live.sid, live.drafts, live.out = 7, [], [3]
    m.streams = {7: live}
    m.converged, m.solo_on, m.rounds, m.buf = True, False, None, None
    m._make_room = lambda: []
    gone.left.set()
    seen = []

    class Staged(Exception):
        pass

    def stage(w, buf, windows):
        seen.append(([s.sid for s in m.filling], list(m.fills)))
        raise Staged

    monkeypatch.setattr(multi, "stage", stage)
    with pytest.raises(Staged):
        m.round()
    assert seen == [([other.sid], [other.sid])]
    assert gone.done and isinstance(gone.error, RequestCancelled)


def test_finish_frees_the_slot_and_keeps_the_points_its_passes_reached():
    from tensorfold.families.qwen4_exp.cuda.multi import MultiDecoder

    m = _decoder([8_000, 8_000])
    a, b = m.filling
    m.link, m.free = None, []
    m.kept = [([5] * 2_048, a.st, {"pos": 2_048}, None)]       # a's system block, kept by a pass before it left
    m._shrink = lambda st, **kw: None
    a.left.set()
    b.left.set()
    gone = m._drop_gone()
    MultiDecoder.finish(m, gone)
    assert m.free == [b.st]                                     # b's slot is free again
    assert [k[1] for k in m.kept] == [a.st]                     # a's slot stays with its kept point


def test_a_replayed_background_stream_keeps_its_cancel_hook():
    left = threading.Event()
    s = Stream([1, 2, 3], 9, background=True, left=left)
    again = s.continued()
    assert again.left is left and not again.gone
    left.set()
    assert again.gone and s.gone


# -- the scheduler: the caller's check reaches the worker ---------------------------------------------------

class FillingDecoder:
    """The scheduler's decoder interface with prompt passes: ``passes`` rounds of prefill, then one token a round.
    Like MultiDecoder it drops a filling stream whose client left before its next pass."""

    def __init__(self, passes: int):
        self.passes = passes
        self.streams, self.filling, self.ran, self.admitted = {}, {}, {}, []

    def live(self):
        return len(self.streams) + len(self.filling)

    def admit(self, s):
        self.admitted.append(s)
        self.filling[id(s)] = s
        self.ran[id(s)] = 0

    def round(self):
        time.sleep(0.002)
        ended = []
        for key, s in list(self.filling.items()):
            if s.gone:
                del self.filling[key]
                s.error, s.done = RequestCancelled("the client left during the prompt"), True
                ended.append(s)
                continue
            self.ran[key] += 1
            if self.ran[key] == self.passes:
                del self.filling[key]
                self.streams[key] = s
                s.take([7])
                if s.done:
                    ended.append(s)
        for s in self.streams.values():
            if not s.done and s not in ended:
                s.take([7])
                if s.done:
                    ended.append(s)
        return ended

    def finish(self, done):
        for s in done:
            self.streams.pop(id(s), None)

    def drop(self):
        out = list(self.streams.values()) + list(self.filling.values())
        self.streams, self.filling = {}, {}
        return out


def test_submit_raises_cancelled_soon_after_the_client_leaves_and_frees_the_lane():
    dec = FillingDecoder(passes=100_000)
    sched = Scheduler(dec, max_streams=2)
    gone = threading.Event()
    result = []

    def caller():
        try:
            sched.submit([1] * 50, 4, None, True, lambda new: False, cancelled=gone.is_set)
        except RequestCancelled as exc:
            result.append(exc)

    t = threading.Thread(target=caller)
    t.start()
    until(lambda: dec.filling, "the prompt to start filling")
    left_at = time.monotonic()
    gone.set()
    t.join(WAIT)
    assert result and isinstance(result[0], RequestCancelled)
    assert time.monotonic() - left_at < 20 * POLL
    until(lambda: dec.live() == 0, "the lane to be free")
    sched.close()


def test_the_other_stream_gets_its_whole_reply():
    dec = FillingDecoder(passes=30)
    sched = Scheduler(dec, max_streams=2)
    gone, tokens, outcome = threading.Event(), [], {}

    def leaver():
        try:
            sched.submit([1] * 50, 4, None, True, lambda new: False, cancelled=gone.is_set)
        except RequestCancelled:
            outcome["left"] = True

    t = threading.Thread(target=leaver)
    t.start()
    until(lambda: dec.filling, "the leaver to fill")
    stats = {}

    def stayer():
        stats.update(sched.submit([2] * 50, 12, None, True, lambda new: tokens.extend(new) and False,
                                  cancelled=lambda: False))

    u = threading.Thread(target=stayer)
    u.start()
    gone.set()
    t.join(WAIT)
    u.join(WAIT)
    assert outcome == {"left": True} and tokens == [7] * 12 and stats["rounds"] == 0
    sched.close()


def test_a_request_whose_client_left_while_queued_is_never_admitted():
    dec = FillingDecoder(passes=60)
    sched = Scheduler(dec, max_streams=1)
    first_done = threading.Event()
    threading.Thread(target=lambda: (sched.submit([1] * 10, 2, None, True, lambda new: False),
                                     first_done.set()), daemon=True).start()
    until(lambda: dec.filling, "the first request to fill")
    gone, raised = threading.Event(), []

    def queued():
        try:
            sched.submit([3] * 10, 2, None, True, lambda new: False, cancelled=gone.is_set)
        except RequestCancelled as exc:
            raised.append(exc)

    t = threading.Thread(target=queued)
    t.start()
    until(lambda: sched.waiting.qsize() == 1, "the second request to queue")
    gone.set()
    t.join(WAIT)
    assert raised and first_done.wait(WAIT)
    assert [s.prompt[0] for s in dec.admitted] == [1]
    sched.close()


def test_a_caller_without_a_cancel_check_waits_without_polling(monkeypatch):
    dec = FillingDecoder(passes=3)
    sched = Scheduler(dec, max_streams=1)
    gets = []
    real_get = queue.Queue.get

    def counting_get(self, block=True, timeout=None):
        gets.append(timeout)
        return real_get(self, block, timeout)

    monkeypatch.setattr(queue.Queue, "get", counting_get)
    stats = sched.submit([1] * 10, 2, None, True, lambda new: False)
    monkeypatch.undo()
    assert stats["rounds"] == 0 and None in gets and POLL not in gets
    sched.close()


# -- the serial engine (one request at a time): asked before each chunk ---------------------------------------

def test_serial_prefill_stops_before_the_next_chunk(monkeypatch):
    from tensorfold.families.qwen4_exp.cuda import decode

    chunks, kept = [], []
    monkeypatch.setattr(decode, "prefill_begin", lambda e, prompt, mtp=True, resume=None: 0)
    monkeypatch.setattr(decode, "ngram_ahead", lambda e, prompt, start: None)
    monkeypatch.setattr(decode, "ngram_first_rows", lambda w, st, prompt, a, b: 0)   # v8.x first-pass read-ahead

    def chunk(e, prompt, start, mtp=True, keep_at=None, end=None):
        chunks.append((start, end))
        if keep_at is not None:
            e.kept = {"state": ("at", keep_at), "tail": None}
        return None

    monkeypatch.setattr(decode, "prefill_chunk", chunk)
    e = SimpleNamespace(prefill_rows=1_000, kept=None, st=SimpleNamespace(), w=None)
    asked = []

    def cancelled():
        asked.append(len(chunks))
        return len(chunks) >= 3

    with pytest.raises(RequestCancelled):
        decode.prefill(e, [1] * 10_000, None, keep_at=9_999, stops=[2_500], keep=lambda p, s, t: kept.append(p),
                       cancelled=cancelled)
    assert chunks == [(0, 1_000), (1_000, 2_000), (2_000, 2_500)]
    assert kept == [2_500]                       # the point a finished chunk reached is still kept
    assert asked == [0, 1, 2, 3]


def test_the_engine_passes_the_check_to_the_scheduler_and_the_serial_paths():
    import inspect

    from tensorfold.families.qwen4_exp.cuda.engine import FlashNextEngine

    for name in ("generate", "_decode", "_serial"):
        assert "cancelled" in inspect.signature(getattr(FlashNextEngine, name)).parameters, name
    assert "cancelled" in inspect.signature(Scheduler.submit).parameters


# -- the server hands its socket check to an engine that takes it ------------------------------------------

def _app(tmp_path, engine):
    pytest.importorskip("jinja2")
    from tensorfold.cuda import server

    template = "{% for m in messages %}{{ m.role }}:{{ m.content }};{% endfor %}assistant:"
    (tmp_path / "tokenizer_config.json").write_text(json.dumps({"chat_template": template}))
    app = server.App.__new__(server.App)
    app.engine = engine
    app.served = "fake-cuda"
    app.tok = SimpleNamespace(encode=lambda text, **kw: SimpleNamespace(ids=[ord(c) for c in text]),
                              decode=lambda ids, **kw: "".join(chr(c) for c in ids))
    app.template = server.ChatTemplate(tmp_path)
    app.default_thinking = False
    app.sampling = {"temperature": 0.0}
    app.max_tokens = 4096
    app.native_context_window = app.context_window = 0
    app.lock = threading.Lock()
    return app


class PromptEngine:
    """A concurrent engine whose prompt takes ``passes`` passes through a real Scheduler and FillingDecoder."""

    eos = (0,)
    concurrent = True

    def __init__(self, passes):
        self.decoder = FillingDecoder(passes)
        self.scheduler = Scheduler(self.decoder, max_streams=2)
        self.seen = []

    def generate(self, prompt, max_tokens, sampling, on_tokens, draft=True, cancelled=None):
        self.seen.append(cancelled)
        return self.scheduler.submit(list(prompt), max_tokens, sampling, draft, on_tokens, cancelled=cancelled)


def test_run_raises_cancelled_and_logs_client_left(tmp_path, capsys):
    engine = PromptEngine(passes=100_000)
    app = _app(tmp_path, engine)
    t0 = time.monotonic()
    with pytest.raises(RequestCancelled):
        app.run({"messages": [{"role": "user", "content": "long"}], "max_tokens": 4}, True, lambda d: True,
                cancelled=lambda: time.monotonic() - t0 > 0.2)
    assert engine.seen and engine.seen[0] is not None
    assert "reason=client-left" in capsys.readouterr().out
    until(lambda: engine.decoder.live() == 0, "the lane to be free")
    engine.scheduler.close()


def test_a_streamed_client_that_closes_during_the_prompt_frees_the_engine(tmp_path):
    """End to end over HTTP, as in #291: the client closes before its first token; the prompt stops at a pass."""

    from tensorfold.cuda import server

    engine = PromptEngine(passes=100_000)              # ~200 s of passes at 2 ms each, were the prompt run out
    app = _app(tmp_path, engine)
    httpd = server.Server(("127.0.0.1", 0), server.make_handler(app))
    httpd.handle_error = lambda *a: None
    worker = threading.Thread(target=httpd.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
    worker.start()
    try:
        body = json.dumps({"messages": [{"role": "user", "content": "x" * 500}], "max_tokens": 8,
                           "stream": True}).encode()
        conn = socket.create_connection(httpd.server_address, timeout=WAIT)
        conn.sendall(b"POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\n"
                     + f"Content-Length: {len(body)}\r\n\r\n".encode() + body)
        until(lambda: engine.decoder.filling, "the prompt to fill")
        conn.shutdown(socket.SHUT_RDWR)
        conn.close()
        left = time.monotonic()
        until(lambda: engine.decoder.live() == 0, "the engine to be free")
        assert time.monotonic() - left < 2.0
        assert all(r < 100_000 for r in engine.decoder.ran.values())
    finally:
        httpd.shutdown()
        httpd.server_close()
        engine.scheduler.close()
