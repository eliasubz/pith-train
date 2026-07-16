import torch

from pithtrain.operators.flash_attn_v4 import flash_attn_func, flash_attn_varlen_func


def test_flash_attn_func_sink_backward() -> None:
    torch.manual_seed(42)
    device = torch.device("cuda")
    batch, seqlen, heads, head_dim = 2, 16, 4, 64
    softmax_scale = head_dim**-0.5

    q = torch.randn(batch, seqlen, heads, head_dim, device=device, dtype=torch.bfloat16)
    k = torch.randn_like(q)
    v = torch.randn_like(q)
    q.requires_grad_()
    k.requires_grad_()
    v.requires_grad_()
    sink = torch.randn(heads, device=device, dtype=torch.bfloat16, requires_grad=True)

    out = flash_attn_func(q, k, v, softmax_scale, causal=True, learnable_sink=sink)
    dout = torch.randn_like(out)

    scores = torch.einsum("bqhd,bkhd->bhqk", q.float(), k.float()) * softmax_scale
    causal_mask = torch.ones(seqlen, seqlen, dtype=torch.bool, device=device).triu(1)
    scores.masked_fill_(causal_mask, -torch.inf)
    sink_logits = sink.float().view(1, heads, 1, 1).expand(batch, heads, seqlen, 1)
    lse = torch.logsumexp(torch.cat((scores, sink_logits), dim=-1), dim=-1)
    dot = (dout.float() * out.detach().float()).sum(-1).transpose(-1, -2)
    expected = (-torch.exp(sink.float().view(1, heads, 1) - lse) * dot).sum((0, 2))

    out.backward(dout)

    torch.testing.assert_close(sink.grad, expected.to(torch.bfloat16), rtol=2e-2, atol=2e-2)

    q_no_sink = q.detach().requires_grad_()
    k_no_sink = k.detach().requires_grad_()
    v_no_sink = v.detach().requires_grad_()
    out_no_sink = flash_attn_func(q_no_sink, k_no_sink, v_no_sink, softmax_scale, causal=True)
    out_no_sink.backward(dout)
    assert q_no_sink.grad is not None
    assert k_no_sink.grad is not None
    assert v_no_sink.grad is not None


def test_flash_attn_varlen_func_sink_backward() -> None:
    torch.manual_seed(42)
    device = torch.device("cuda")
    seqlens = (5, 7)
    total_tokens, heads, head_dim = sum(seqlens), 4, 64
    softmax_scale = head_dim**-0.5
    cu_seqlens = torch.tensor((0, seqlens[0], total_tokens), device=device, dtype=torch.int32)

    q = torch.randn(total_tokens, heads, head_dim, device=device, dtype=torch.bfloat16)
    k = torch.randn_like(q)
    v = torch.randn_like(q)
    q.requires_grad_()
    k.requires_grad_()
    v.requires_grad_()
    sink = torch.randn(heads, device=device, dtype=torch.bfloat16, requires_grad=True)

    out = flash_attn_varlen_func(
        q,
        k,
        v,
        cu_seqlens,
        max(seqlens),
        softmax_scale,
        causal=True,
        learnable_sink=sink,
    )
    dout = torch.randn_like(out)

    dot = (dout.float() * out.detach().float()).sum(-1).transpose(0, 1)
    expected = torch.zeros_like(sink, dtype=torch.float32)
    start = 0
    for seqlen in seqlens:
        end = start + seqlen
        scores = torch.einsum("qhd,khd->hqk", q[start:end].float(), k[start:end].float())
        scores *= softmax_scale
        causal_mask = torch.ones(seqlen, seqlen, dtype=torch.bool, device=device).triu(1)
        scores.masked_fill_(causal_mask, -torch.inf)
        sink_logits = sink.float().view(heads, 1, 1).expand(heads, seqlen, 1)
        lse = torch.logsumexp(torch.cat((scores, sink_logits), dim=-1), dim=-1)
        expected += (-torch.exp(sink.float().view(heads, 1) - lse) * dot[:, start:end]).sum(-1)
        start = end

    out.backward(dout)

    torch.testing.assert_close(sink.grad, expected.to(torch.bfloat16), rtol=2e-2, atol=2e-2)

    q_no_sink = q.detach().requires_grad_()
    k_no_sink = k.detach().requires_grad_()
    v_no_sink = v.detach().requires_grad_()
    out_no_sink = flash_attn_varlen_func(
        q_no_sink,
        k_no_sink,
        v_no_sink,
        cu_seqlens,
        max(seqlens),
        softmax_scale,
        causal=True,
    )
    out_no_sink.backward(dout)
    assert q_no_sink.grad is not None
    assert k_no_sink.grad is not None
    assert v_no_sink.grad is not None
