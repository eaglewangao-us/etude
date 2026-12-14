"""chunk_kda_bf16's reference evaluates the delta rule in chunks; in exact arithmetic that is
the token-by-token recurrence. At fp64 the two must agree to rounding, across sequence
boundaries and chunks cut short at a sequence's end, or the golden is not KDA."""

import pytest

torch = pytest.importorskip("torch")

from maestro_etude.operators import load_operator  # noqa: E402


def _recurrence(x: dict, h: int, d: int) -> tuple:
    """The KDA recurrence one token at a time, in fp64, written apart from reference.py."""
    f = torch.float64
    t = x["qkv"].shape[0]
    q, k, v = (a.to(f).reshape(t, h, d) for a in x["qkv"].split(h * d, dim=-1))
    q = q / torch.sqrt((q * q).sum(-1, keepdim=True) + 1e-6) * d**-0.5
    k = k / torch.sqrt((k * k).sum(-1, keepdim=True) + 1e-6)
    raw = x["g_raw"].to(f).reshape(t, h, d) + x["dt_bias"].to(f).reshape(1, h, d)
    decay = torch.exp(-5.0 / (1 + torch.exp(-x["a_log"].to(f).exp().reshape(1, h, 1) * raw)))
    beta = 1 / (1 + torch.exp(-x["b_raw"].to(f)))
    pool = x["ssm_state"].to(f).clone()
    out = torch.empty(t, h, d, dtype=f)
    cu = x["cu_seqlens"].tolist()
    for seq, slot in enumerate(x["state_indices"].tolist()):
        s = pool[slot].clone()  # [H, V, K]
        for i in range(cu[seq], cu[seq + 1]):
            s = s * decay[i].unsqueeze(1)
            corr = (v[i] - (s * k[i].unsqueeze(1)).sum(-1)) * beta[i].unsqueeze(-1)
            s = s + corr.unsqueeze(-1) * k[i].unsqueeze(1)
            out[i] = (s * q[i].unsqueeze(1)).sum(-1)
        pool[slot] = s
    return out.reshape(t, h * d), pool


@pytest.mark.parametrize(
    "tokens,seqs,heads",
    [(200, 1, 2), (300, 3, 3)],  # chunks of 64 cut short: 200 = 3*64 + 8, 100 = 64 + 36
)
@pytest.mark.parametrize("dist", ["basic", "outlier", "boundary"])
def test_chunk_kda_reference_is_the_recurrence_at_fp64(tokens, seqs, heads, dist):
    op = load_operator("chunk_kda_bf16")
    dims = {"num_tokens": tokens, "num_seqs": seqs, "num_heads": heads, "head_dim": 128}
    x = op.inputs.make_inputs(dims, dist=dist, generator=torch.Generator().manual_seed(7))
    golden = {k: (v.double() if v.is_floating_point() else v.clone()) for k, v in x.items()}
    with torch.no_grad():
        out = op.reference.Model(heads, 128)(**golden)
    want_out, want_pool = _recurrence(x, heads, 128)

    def rel(a, b):
        return ((a - b).norm() / b.norm()).item()

    assert rel(out, want_out) < 1e-12
    assert rel(golden["ssm_state"][1:], want_pool[1:]) < 1e-12
    assert torch.equal(golden["ssm_state"][0], x["ssm_state"][0].double())  # the null slot
