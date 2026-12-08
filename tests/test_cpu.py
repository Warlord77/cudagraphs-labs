"""CPU-only tests: run anywhere with `pytest`.

GPU benchmarks can't run in CI without a GPU, so these cover the logic the
GPU labs depend on: bucket selection, the dispatcher, and the toy model's
KV-cache decode path (checked against its own prefill).
"""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
for sub in ("", "labs/04_dynamic_shapes", "labs/05_llm_workload", "labs/06_vllm_dispatch"):
    sys.path.insert(0, str(ROOT / sub))

from batch_descriptor import BatchDescriptor  # noqa: E402
from graph_buckets import make_capture_sizes, padding_report, pick_bucket  # noqa: E402
from graph_manager import AttnGraphSupport, GraphManager, Policy, RuntimeMode, capture_sizes  # noqa: E402


# ----------------------------------------------------------------- buckets
def test_capture_sizes_shape():
    assert make_capture_sizes(32) == [1, 2, 4, 8, 16, 24, 32]
    assert make_capture_sizes(3) == [1, 2]


def test_vllm_style_sizes_switch_to_16_after_256():
    s = capture_sizes(320)
    assert s[-3:] == [288, 304, 320] and 256 in s and 264 not in s


@pytest.mark.parametrize("n,expected", [(1, 1), (3, 4), (5, 8), (13, 16), (64, 64), (65, None)])
def test_pick_bucket(n, expected):
    assert pick_bucket(n, make_capture_sizes(64)) == expected


def test_padding_report_counts_eager():
    r = padding_report([5, 100], make_capture_sizes(64))
    assert r["eager_fallbacks"] == 1 and r["padding_rows"] == 3


# ----------------------------------------------------------------- descriptor
def test_descriptor_validation():
    with pytest.raises(ValueError):
        BatchDescriptor(num_tokens=16, num_reqs=10, uniform=True)   # 1.6 tokens/request
    with pytest.raises(ValueError):
        BatchDescriptor(num_tokens=3, num_reqs=4)


def test_descriptor_from_scheduler_output():
    assert BatchDescriptor.from_tokens_per_req([1] * 10).is_pure_decode
    assert not BatchDescriptor.from_tokens_per_req([1, 1, 200]).uniform


# ----------------------------------------------------------------- dispatcher
def test_decode_gets_full_graph_padded_by_requests():
    d = GraphManager(max_decode_reqs=32).dispatch(BatchDescriptor(10, 10, uniform=True))
    assert d.mode is RuntimeMode.FULL and d.key.num_reqs == 16


def test_mixed_batch_goes_piecewise_by_tokens():
    d = GraphManager().dispatch(BatchDescriptor.from_tokens_per_req([1, 1, 1, 200]))
    assert d.mode is RuntimeMode.PIECEWISE and d.key.num_tokens == 208


def test_single_long_prefill_is_not_uniform_decode():
    d = GraphManager(attn_support=AttnGraphSupport.UNIFORM_BATCH).dispatch(
        BatchDescriptor.from_tokens_per_req([37]))
    assert d.mode is RuntimeMode.PIECEWISE


def test_too_big_falls_back_to_eager():
    d = GraphManager(max_num_tokens=512).dispatch(BatchDescriptor.from_tokens_per_req([2000]))
    assert d.mode is RuntimeMode.NONE


def test_backend_capability_unlocks_full_graphs():
    spec = BatchDescriptor.from_tokens_per_req([4] * 8)
    assert GraphManager(attn_support=AttnGraphSupport.UNIFORM_SINGLE_TOKEN_DECODE).dispatch(spec).mode is RuntimeMode.PIECEWISE
    assert GraphManager(attn_support=AttnGraphSupport.UNIFORM_BATCH).dispatch(spec).mode is RuntimeMode.FULL


def test_full_decode_only_policy_runs_mixed_eagerly():
    gm = GraphManager(policy=Policy.FULL_DECODE_ONLY)
    assert gm.dispatch(BatchDescriptor.from_tokens_per_req([1, 300])).mode is RuntimeMode.NONE


def test_cache_captures_once_per_key():
    gm = GraphManager()
    for n in (10, 11, 12, 16, 10):
        gm.run(BatchDescriptor(n, n, uniform=True))
    assert gm.stats["captures"] == 1 and gm.stats["cache_hits"] == 4


# ----------------------------------------------------------------- toy model
def test_kv_cache_decode_matches_prefill():
    torch = pytest.importorskip("torch")
    from tiny_llm import Config, build

    cfg = Config(hidden=64, heads=4, layers=2, max_batch=2, max_len=16)
    model = build(cfg, device="cpu")
    seq = torch.randn(1, 6, cfg.hidden)

    expected = model.prefill(seq)[0]                       # [6, hidden]
    got = []
    for t in range(seq.shape[1]):                          # feed tokens one by one
        lens = torch.tensor([t])
        got.append(model.decode(seq[:, t], lens)[0])
    assert torch.allclose(torch.stack(got), expected, atol=1e-4)
