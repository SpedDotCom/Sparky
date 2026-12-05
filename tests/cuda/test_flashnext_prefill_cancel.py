"""#291 on a GPU: a prompt whose client left stops at its next pass, frees its slot, and leaves every other reply's
bits (decoding, filling beside it, or admitted after it into its slot) equal to a fresh serial run."""

import threading

import pytest
import torch

if not torch.cuda.is_available():
    pytest.skip("CUDA only", allow_module_level=True)

from test_flashnext_forward import _model  # noqa: E402
from test_flashnext_fork_lanes import fresh  # noqa: E402
from test_flashnext_prompt_cache import _prompt  # noqa: E402

from tensorfold.cuda.streams import Stream  # noqa: E402
from tensorfold.engine.exact_sampling import Sampling  # noqa: E402
from tensorfold.families.qwen4_exp.cuda.decode import Engine, prefill  # noqa: E402
from tensorfold.families.qwen4_exp.cuda.multi import MultiDecoder  # noqa: E402
from tensorfold.server.cancellation import RequestCancelled  # noqa: E402

SAMPLINGS = [None, Sampling(seed=41, top_k=20, top_p=0.95)]


def _drain(dec):
    while dec.live():
        dec.finish(dec.round())


@pytest.mark.parametrize("sampling", SAMPLINGS)
def test_a_lone_prompt_stops_at_the_next_pass_and_its_slot_serves_the_next_request(sampling):
    w = _model()
    dec = MultiDecoder(w, slots=2, capacity=1024, depth=3, confidence=0.3, stop_eos=False, prefill_rows=64)
    free = len(dec.free)
    gone = Stream(_prompt(900, seed=61), 10, sampling, stop_eos=False, left=threading.Event())
    dec.admit(gone)
    passes, real = [0], dec._pass

    def counted():
        passes[0] += 1
        if passes[0] == 3:
            gone.left.set()                      # the client leaves during the third pass
        return real()

    dec._pass = counted
    ended = dec.round()                          # alone: every pass in this one call, as for a long prompt
    assert passes[0] == 3 and ended == [gone]
    assert isinstance(gone.error, RequestCancelled) and gone.out == []
    dec.finish(ended)
    assert dec.live() == 0 and len(dec.free) == free
    dec._pass = real
    after = Stream(_prompt(300, seed=62), 12, sampling, stop_eos=False)
    dec.admit(after)
    _drain(dec)
    assert after.out == fresh(w, after.prompt, sampling, "bf16", 12)


@pytest.mark.parametrize("sampling", SAMPLINGS)
def test_other_streams_keep_their_bits_when_a_neighbour_leaves_mid_prompt(sampling):
    w = _model()
    dec = MultiDecoder(w, slots=3, capacity=1024, depth=3, confidence=0.3, stop_eos=False, prefill_rows=128)
    decoding = Stream(_prompt(40, seed=71), 30, sampling, stop_eos=False)
    filling = Stream(_prompt(700, seed=72), 14, sampling, stop_eos=False)
    gone = Stream(_prompt(800, seed=73), 14, sampling, stop_eos=False, left=threading.Event())
    dec.admit(decoding)
    while not decoding.out:
        dec.finish(dec.round())
    dec.admit(filling)
    dec.admit(gone)
    while dec.live():
        dec.finish(dec.round())
        if not gone.left.is_set() and gone.sid in dec.fills and dec.fills[gone.sid][2] > 0:
            gone.left.set()                      # after its first pass, with the others still running
    assert gone.left.is_set(), "the prompt never started filling"
    assert isinstance(gone.error, RequestCancelled) and gone.out == []
    assert decoding.out == fresh(w, decoding.prompt, sampling, "bf16", 30)
    assert filling.out == fresh(w, filling.prompt, sampling, "bf16", 14)
    again = Stream(list(gone.prompt), 14, sampling, stop_eos=False)       # the same prompt, asked again
    dec.admit(again)
    _drain(dec)
    assert again.out == fresh(w, gone.prompt, sampling, "bf16", 14)


def test_a_kept_point_reached_before_the_client_left_resumes_exactly():
    """Message-start points the passes reached stay kept; a next request resumes from one with fresh bits."""

    w = _model()
    prefix = _prompt(500, seed=81)
    dec = MultiDecoder(w, slots=2, capacity=1024, depth=3, confidence=0.3, stop_eos=False, prefill_rows=128,
                       points=lambda ids: [len(prefix)] if len(ids) > len(prefix) else [])
    gone = Stream(prefix + _prompt(400, seed=82), 10, None, stop_eos=False, left=threading.Event())
    dec.admit(gone)
    dec.arrived = lambda: True                   # one pass a round
    while dec.fills[gone.sid][2] < len(prefix) + 128:
        dec.finish(dec.round())
    gone.left.set()
    dec.finish(dec.round())
    dec.arrived = lambda: False
    assert isinstance(gone.error, RequestCancelled) and dec.live() == 0
    assert any(len(k[0]) == len(prefix) for k in dec.kept)
    later = Stream(prefix + _prompt(60, seed=83), 12, None, stop_eos=False)
    dec.admit(later)
    assert later.cached == len(prefix)
    _drain(dec)
    assert later.out == fresh(w, later.prompt, None, "bf16", 12)


def test_the_serial_engine_stops_between_chunks_and_serves_the_next_prompt_exactly():
    w = _model()
    e = Engine(w, capacity=1024, max_rows=8, prefill_rows=64)
    chunks = []

    def cancelled():
        chunks.append(1)
        return len(chunks) > 3

    with pytest.raises(RequestCancelled):
        prefill(e, _prompt(900, seed=91), None, cancelled=cancelled)
    assert len(chunks) == 4
    prompt = _prompt(200, seed=92)
    first = prefill(e, prompt, None)
    from tensorfold.families.qwen4_exp.cuda.decode import serial_decode

    out = serial_decode(e, first, 10, None, stop_eos=False).tokens
    assert out == fresh(w, prompt, None, "bf16", 10)
