# Copyright (C) 2024, Tri Dao.

import math

import torch
import torch.nn.functional as F

import pytest

from einops import rearrange

from causal_conv1d.causal_conv1d_interface import causal_conv1d_fn, causal_conv1d_ref
from causal_conv1d.causal_conv1d_interface import causal_conv1d_update, causal_conv1d_update_ref
from causal_conv1d.causal_conv1d_varlen import causal_conv1d_varlen_states, causal_conv1d_varlen_states_ref


def _max_abs_diff(a: torch.Tensor, b: torch.Tensor) -> float:
    return (a.float() - b.float()).abs().max().item()


def _conv1d_bwd_once(*, seed: int, channel_last: bool):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    device = "cuda"
    itype = torch.bfloat16
    dim = 1024
    seqlen = 2048
    width = 4

    batch = 4
    if not channel_last:
        x = torch.randn(batch, dim, seqlen, device=device, dtype=itype).requires_grad_()
    else:
        x = torch.randn(batch, seqlen, dim, device=device, dtype=itype).transpose(1, 2).requires_grad_()
    weight = torch.randn(dim, width, device=device, dtype=torch.float32, requires_grad=True)
    bias = torch.randn(dim, device=device, dtype=torch.float32, requires_grad=True)
    g = torch.randn_like(x)
    out = causal_conv1d_fn(x, weight, bias, activation="silu")
    out.backward(g)
    torch.cuda.synchronize()
    return x.grad.detach().clone(), weight.grad.detach().clone(), bias.grad.detach().clone()


def _set_torch_deterministic(enabled: bool) -> bool:
    old = torch.are_deterministic_algorithms_enabled()
    torch.use_deterministic_algorithms(enabled)
    return old


@pytest.mark.parametrize("return_final_states", [False, True])
# @pytest.mark.parametrize("return_final_states", [True])
@pytest.mark.parametrize("has_initial_states", [False, True])
# @pytest.mark.parametrize("has_initial_states", [False])
@pytest.mark.parametrize("channel_last", [False, True])
# @pytest.mark.parametrize('channel_last', [True])
@pytest.mark.parametrize("itype", [torch.float32, torch.float16, torch.bfloat16])
# @pytest.mark.parametrize('itype', [torch.float16])
@pytest.mark.parametrize("silu_activation", [False, True])
# @pytest.mark.parametrize('silu_activation', [True])
@pytest.mark.parametrize("has_bias", [False, True])
# @pytest.mark.parametrize('has_bias', [True])
@pytest.mark.parametrize("width", [2, 3, 4])
# @pytest.mark.parametrize('width', [3])
@pytest.mark.parametrize(
    "seqlen", [1, 2, 8, 16, 32, 64, 128, 129, 130, 151, 256, 372, 512, 784, 1024, 1134, 2048, 4096]
)
# @pytest.mark.parametrize('seqlen', [8, 16, 32, 64, 128, 256, 512, 784, 1024, 2048, 4096])
# @pytest.mark.parametrize('seqlen', [128])
@pytest.mark.parametrize('dim', [64, 4096 + 32])
# @pytest.mark.parametrize('dim', [64])
def test_causal_conv1d(dim, seqlen, width, has_bias, silu_activation, itype, channel_last, has_initial_states, return_final_states):
    if not channel_last and (has_initial_states or return_final_states):
        pytest.skip("Only channel_last support initial_states or return_final_states")
    device = "cuda"
    rtol, atol = (3e-4, 1e-3) if itype == torch.float32 else (3e-3, 5e-3)
    if itype == torch.bfloat16:
        rtol, atol = 1e-2, 5e-2
    rtolw, atolw = (1e-3, 1e-3)
    # set seed
    torch.random.manual_seed(0)
    batch = 2
    # batch = 1
    if not channel_last:
        x = torch.randn(batch, 4096 + dim + 64, seqlen, device=device, dtype=itype)[:, 4096:4096 + dim, :].requires_grad_()
    else:
        x = rearrange(
            torch.randn(batch, seqlen, 4096 + dim + 64, device=device, dtype=itype)[:, :, 4096:4096 + dim], "b s d -> b d s"
        ).requires_grad_()
    weight = torch.randn(dim, width, device=device, dtype=torch.float32, requires_grad=True)
    if has_bias:
        bias = torch.randn(dim, device=device, dtype=torch.float32, requires_grad=True)
    else:
        bias = None
    if has_initial_states:
        initial_states = torch.randn(batch, width - 1, dim, device=device, dtype=itype).transpose(1, 2).requires_grad_()
    else:
        initial_states = None
    x_ref = x.detach().clone().requires_grad_()
    weight_ref = weight.detach().clone().requires_grad_()
    bias_ref = bias.detach().clone().requires_grad_() if bias is not None else None
    initial_states_ref = initial_states.detach().clone().requires_grad_() if initial_states is not None else None
    activation = None if not silu_activation else "silu"
    out = causal_conv1d_fn(x, weight, bias, initial_states=initial_states, return_final_states=return_final_states,
                           activation=activation)
    out_ref = causal_conv1d_ref(x_ref, weight_ref, bias_ref, initial_states=initial_states_ref, return_final_states=return_final_states, activation=activation)
    if return_final_states:
        out, final_states = out
        out_ref, final_states_ref = out_ref
        print(f"Final states max diff: {(final_states - final_states_ref).abs().max().item()}")
        print(f"Final states mean diff: {(final_states - final_states_ref).abs().mean().item()}")
        assert torch.allclose(final_states, final_states_ref, rtol=rtol, atol=atol)

    print(f"Output max diff: {(out - out_ref).abs().max().item()}")
    print(f"Output mean diff: {(out - out_ref).abs().mean().item()}")
    assert torch.allclose(out, out_ref, rtol=rtol, atol=atol)

    if return_final_states:
        out += F.sigmoid(final_states).sum(dim=-1, keepdim=True)
        out_ref += F.sigmoid(final_states_ref).sum(dim=-1, keepdim=True)

    g = torch.randn_like(out)
    out.backward(g)
    out_ref.backward(g)

    print(f"dx max diff: {(x.grad - x_ref.grad).abs().max().item()}")
    print(f"dweight max diff: {(weight.grad - weight_ref.grad).abs().max().item()}")
    if has_bias:
        print(f"dbias max diff: {(bias.grad - bias_ref.grad).abs().max().item()}")
    if has_initial_states:
        print(f"dinitial_states max diff: {(initial_states.grad - initial_states_ref.grad).abs().max().item()}")

    assert torch.allclose(x.grad, x_ref.grad.to(dtype=itype), rtol=rtol, atol=atol)
    assert torch.allclose(weight.grad, weight_ref.grad, rtol=rtolw, atol=atolw)
    if has_bias:
        assert torch.allclose(bias.grad, bias_ref.grad, rtol=rtolw, atol=atolw)
    if has_initial_states:
        assert torch.allclose(initial_states.grad, initial_states_ref.grad.to(dtype=itype), rtol=rtol, atol=atol)


@pytest.mark.parametrize("itype", [torch.float32, torch.float16, torch.bfloat16])
# @pytest.mark.parametrize('itype', [torch.float16])
@pytest.mark.parametrize("silu_activation", [False, True])
# @pytest.mark.parametrize('silu_activation', [True])
@pytest.mark.parametrize("has_bias", [False, True])
# @pytest.mark.parametrize('has_bias', [True])
@pytest.mark.parametrize("has_cache_seqlens", [False, True])
# @pytest.mark.parametrize('has_cache_seqlens', [True])
@pytest.mark.parametrize("seqlen", [1, 4, 5])
# @pytest.mark.parametrize('seqlen', [4])
@pytest.mark.parametrize("width", [2, 3, 4])
# @pytest.mark.parametrize('width', [4])
@pytest.mark.parametrize("dim", [2048, 2048 + 16, 4096])
# @pytest.mark.parametrize("dim", [2048])
def test_causal_conv1d_update(dim, width, seqlen, has_cache_seqlens, has_bias, silu_activation, itype):
    device = "cuda"
    rtol, atol = (3e-4, 1e-3) if itype == torch.float32 else (3e-3, 5e-3)
    if itype == torch.bfloat16:
        rtol, atol = 1e-2, 5e-2
    rtolw, atolw = (1e-3, 1e-3)
    # set seed
    torch.random.manual_seed(0)
    batch = 64
    # batch = 1
    # dim = 64
    x = torch.randn(batch, seqlen, dim, device=device, dtype=itype).transpose(-1, -2)
    state_len = torch.randint(width - 1, width + 10, (1,)).item()
    conv_state = torch.randn(batch, state_len, dim, device=device, dtype=itype).transpose(-1, -2)
    weight = torch.randn(dim, width, device=device, dtype=torch.float32, requires_grad=True)
    if has_bias:
        bias = torch.randn(dim, device=device, dtype=torch.float32, requires_grad=True)
    else:
        bias = None
    conv_state_ref = conv_state.detach().clone()
    activation = None if not silu_activation else "silu"
    cache_seqlens = (torch.randint(0, 1024, (batch,), dtype=torch.int32, device=device)
                     if has_cache_seqlens else None)
    out = causal_conv1d_update(x, conv_state, weight, bias, activation=activation, cache_seqlens=cache_seqlens)
    out_ref = causal_conv1d_update_ref(x, conv_state_ref, weight, bias, activation=activation, cache_seqlens=cache_seqlens)

    print(f"Output max diff: {(out - out_ref).abs().max().item()}")
    print(f"Output mean diff: {(out - out_ref).abs().mean().item()}")
    assert torch.equal(conv_state, conv_state_ref)
    assert torch.allclose(out, out_ref, rtol=rtol, atol=atol)

@pytest.mark.parametrize("itype", [torch.float32, torch.float16, torch.bfloat16])
# @pytest.mark.parametrize('itype', [torch.float16])
@pytest.mark.parametrize("silu_activation", [False, True])
# @pytest.mark.parametrize('silu_activation', [True])
@pytest.mark.parametrize("has_bias", [False, True])
# @pytest.mark.parametrize('has_bias', [True])
@pytest.mark.parametrize("has_cache_seqlens", [False, True])
# @pytest.mark.parametrize('has_cache_seqlens', [True])
@pytest.mark.parametrize("seqlen", [1, 4, 5])
# @pytest.mark.parametrize('seqlen', [4])
@pytest.mark.parametrize("width", [2, 3, 4])
# @pytest.mark.parametrize('width', [4])
@pytest.mark.parametrize("dim", [2048, 2048 + 16, 4096])
# @pytest.mark.parametrize("dim", [2048])
def test_causal_conv1d_update_with_batch_gather(dim, width, seqlen, has_cache_seqlens, has_bias, silu_activation, itype):
    device = "cuda"
    rtol, atol = (3e-4, 1e-3) if itype == torch.float32 else (3e-3, 5e-3)
    if itype == torch.bfloat16:
        rtol, atol = 1e-2, 5e-2
    rtolw, atolw = (1e-3, 1e-3)
    # set seed
    torch.random.manual_seed(0)
    batch = 64
    # batch = 1
    # dim = 64
    x = torch.randn(batch, seqlen, dim, device=device, dtype=itype).transpose(-1, -2)
    state_len = torch.randint(width - 1, width + 10, (1,)).item()

    total_entries = 10 * batch
    conv_state = torch.randn(total_entries, state_len, dim, device=device, dtype=itype).transpose(-1, -2)
    conv_state_indices = torch.randperm(total_entries)[:batch].to(dtype=torch.int32, device=device)

    weight = torch.randn(dim, width, device=device, dtype=torch.float32, requires_grad=True)
    if has_bias:
        bias = torch.randn(dim, device=device, dtype=torch.float32, requires_grad=True)
    else:
        bias = None
    conv_state_ref = conv_state[conv_state_indices, :].detach().clone()
    activation = None if not silu_activation else "silu"
    cache_seqlens = (torch.randint(0, 1024, (batch,), dtype=torch.int32, device=device)
                     if has_cache_seqlens else None)
    out = causal_conv1d_update(x, conv_state, weight, bias, activation=activation,
                               cache_seqlens=cache_seqlens, conv_state_indices=conv_state_indices)
    out_ref = causal_conv1d_update_ref(x, conv_state_ref, weight, bias, activation=activation, cache_seqlens=cache_seqlens)

    print(f"Output max diff: {(out - out_ref).abs().max().item()}")
    print(f"Output mean diff: {(out - out_ref).abs().mean().item()}")
    assert torch.equal(conv_state[conv_state_indices, :], conv_state_ref)
    assert torch.allclose(out, out_ref, rtol=rtol, atol=atol)


@pytest.mark.parametrize("itype", [torch.float32, torch.float16, torch.bfloat16])
# @pytest.mark.parametrize('itype', [torch.float16])
@pytest.mark.parametrize("silu_activation", [False, True])
# @pytest.mark.parametrize('silu_activation', [True])
@pytest.mark.parametrize("has_bias", [False, True])
# @pytest.mark.parametrize('has_bias', [True])
@pytest.mark.parametrize("has_cache_seqlens", [False])#, True])
# @pytest.mark.parametrize('has_cache_seqlens', [True])
@pytest.mark.parametrize("seqlen", [1, 4, 5])
# @pytest.mark.parametrize('seqlen', [4])
@pytest.mark.parametrize("width", [2, 3, 4])
# @pytest.mark.parametrize('width', [4])
@pytest.mark.parametrize("dim", [2048, 2048 + 16, 4096])
# @pytest.mark.parametrize("dim", [2048])
def test_causal_conv1d_update_with_padding(dim, width, seqlen, has_cache_seqlens, has_bias, silu_activation, itype):
    device = "cuda"
    rtol, atol = (3e-4, 1e-3) if itype == torch.float32 else (3e-3, 5e-3)
    if itype == torch.bfloat16:
        rtol, atol = 1e-2, 5e-2
    # set seed
    torch.random.manual_seed(0)
    batch = 64
    x = torch.randn(batch, seqlen, dim, device=device, dtype=itype).transpose(-1, -2)
    state_len = torch.randint(width - 1, width + 10, (1,)).item()

    total_entries = 10 * batch
    conv_state = torch.randn(total_entries, state_len, dim, device=device, dtype=itype).transpose(-1, -2)

    # Introduce padding by setting some indices to -1
    num_valid_requests = batch // 2
    num_padded_requests = batch - num_valid_requests

    valid_indices = torch.randperm(total_entries)[:num_valid_requests].to(device=device)
    padded_indices = torch.full((num_padded_requests,), -1, device=device)

    # Shuffle the valid and padded indices together
    combined_indices = torch.cat([valid_indices, padded_indices])
    perm = torch.randperm(batch, device=device)
    conv_state_indices = combined_indices[perm].to(dtype=torch.int32)

    weight = torch.randn(dim, width, device=device, dtype=torch.float32)
    bias = torch.randn(dim, device=device, dtype=torch.float32) if has_bias else None

    activation = "silu" if silu_activation else None

    has_cache_seqlens = False
    cache_seqlens = None
    #cache_seqlens = (torch.randint(0, 1024, (batch,), dtype=torch.int32, device=device)
    #                 if has_cache_seqlens else None)

    # Clone original state for later comparison
    conv_state_original = conv_state.clone()

    # Run the main function with padded indices
    out = causal_conv1d_update(x, conv_state, weight, bias, activation=activation,
                               cache_seqlens=cache_seqlens, conv_state_indices=conv_state_indices)

    # Manually compute the reference output and expected final state
    out_ref = torch.zeros_like(out)
    conv_state_expected = conv_state_original.clone()
    valid_mask = conv_state_indices != -1

    # Only compute the reference for the valid (non-padded) requests
    if num_valid_requests > 0:
        x_valid = x[valid_mask]
        conv_state_indices_valid = conv_state_indices[valid_mask]
        # This will be modified in-place by the ref function to get the expected updated state
        conv_state_valid_updated = conv_state_original[conv_state_indices_valid, :].detach().clone()
        cache_seqlens_valid = cache_seqlens[valid_mask] if has_cache_seqlens else None

        out_ref_valid = causal_conv1d_update_ref(x_valid, conv_state_valid_updated, weight, bias,
                                                 activation=activation, cache_seqlens=cache_seqlens_valid)
        out_ref[valid_mask] = out_ref_valid
        # Place the updated states into our expected full state tensor
        conv_state_expected[conv_state_indices_valid] = conv_state_valid_updated


    print(f"Output max diff: {(out - out_ref).abs().max().item()}")
    print(f"Output mean diff: {(out - out_ref).abs().mean().item()}")

    # The output for padded tokens should be exactly zero
    assert torch.all(out[~valid_mask] == 0)
    assert torch.allclose(out[valid_mask], out_ref[valid_mask], rtol=rtol, atol=atol)

    # Check that conv_state was updated correctly for valid tokens and untouched otherwise
    assert torch.equal(conv_state, conv_state_expected)


@pytest.mark.parametrize("itype", [torch.float32, torch.float16, torch.bfloat16])
# @pytest.mark.parametrize('itype', [torch.float16])
@pytest.mark.parametrize("dim", [2048, 2048 + 16, 4096])
# @pytest.mark.parametrize("dim", [2048])
def test_causal_conv1d_get_states(dim, itype):
    device = "cuda"
    # set seed
    torch.random.manual_seed(0)
    seqlens = torch.randint(1, 32, (100,), device=device)
    total_seqlen = seqlens.sum().item()
    x = torch.randn(total_seqlen, dim, device=device, dtype=itype)
    cu_seqlens = F.pad(seqlens.cumsum(0), (1, 0))
    state_len = 20
    out = causal_conv1d_varlen_states(x, cu_seqlens, state_len)
    out_ref = causal_conv1d_varlen_states_ref(x, cu_seqlens, state_len)
    assert torch.equal(out, out_ref)


# @pytest.mark.parametrize("channel_last", [False, True])
@pytest.mark.parametrize('channel_last', [True])
# @pytest.mark.parametrize("itype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize('itype', [torch.bfloat16])
# @pytest.mark.parametrize("silu_activation", [False, True])
@pytest.mark.parametrize('silu_activation', [True])
# @pytest.mark.parametrize("has_bias", [False, True])
@pytest.mark.parametrize('has_bias', [True])
# @pytest.mark.parametrize("width", [2, 3, 4])
@pytest.mark.parametrize('width', [4])
@pytest.mark.parametrize(
    # "seqlen", [8, 16, 32, 64, 128, 151, 256, 372, 512, 784, 1024, 1134, 2048, 4096]
    "seqlen", [2048]
)
# @pytest.mark.parametrize('seqlen', [8, 16, 32, 64, 128, 256, 512, 784, 1024, 2048, 4096])
# @pytest.mark.parametrize('seqlen', [128])
def test_causal_conv1d_race_condition(seqlen, width, has_bias, silu_activation, itype, channel_last):
    device = "cuda"
    # set seed
    torch.random.manual_seed(0)
    batch = 2
    # batch = 1
    dim = 4096 + 32  # Try dim not divisible by 64
    # dim = 64
    if not channel_last:
        x = torch.randn(batch, 4096 + dim + 64, seqlen, device=device, dtype=itype)[:, 4096:4096 + dim, :].requires_grad_()
    else:
        x = rearrange(
            torch.randn(batch, seqlen, 4096 + dim + 64, device=device, dtype=itype)[:, :, 4096:4096 + dim], "b s d -> b d s"
        ).requires_grad_()
    weight = torch.randn(dim, width, device=device, dtype=torch.float32, requires_grad=True)
    if has_bias:
        bias = torch.randn(dim, device=device, dtype=torch.float32, requires_grad=True)
    else:
        bias = None
    activation = None if not silu_activation else "silu"
    out0 = causal_conv1d_fn(x, weight, bias, activation=activation)
    g = torch.randn_like(out0)
    dx0, dw0, db0 = torch.autograd.grad(out0, (x, weight, bias), g)
    dw_atol = 1e-4
    db_atol = 1e-4

    for i in range(10000):
        out = causal_conv1d_fn(x, weight, bias, activation=activation)
        dx, dw, db = torch.autograd.grad(out, (x, weight, bias), g)
        dw_equal = torch.allclose(dw, dw0, atol=dw_atol)
        # if not dw_equal:
        #     breakpoint()
        if has_bias:
            db_equal = torch.allclose(db, db0, atol=db_atol)
            # if not db_equal:
            #     breakpoint()
        assert torch.equal(out, out0)
        assert torch.equal(dx, dx0)
        assert dw_equal
        if has_bias:
            assert dw_equal


@pytest.mark.parametrize("itype", [torch.float32, torch.float16, torch.bfloat16])
# @pytest.mark.parametrize('itype', [torch.float16])
@pytest.mark.parametrize("silu_activation", [False, True])
# @pytest.mark.parametrize('silu_activation', [False])
@pytest.mark.parametrize("has_bias", [False, True])
# @pytest.mark.parametrize('has_bias', [False])
@pytest.mark.parametrize("width", [2, 3, 4])
# @pytest.mark.parametrize('width', [2])
@pytest.mark.parametrize(
    "seqlen", [8, 16, 32, 64, 128, 151, 256, 372, 512, 784, 1024, 1134, 2048, 4096]
)
# @pytest.mark.parametrize('seqlen', [8, 16, 32, 64, 128, 256, 512, 784, 1024, 2048, 4096])
# @pytest.mark.parametrize('seqlen', [2048])
@pytest.mark.parametrize('dim', [64, 4096 + 32])
# @pytest.mark.parametrize('dim', [64])
def test_causal_conv1d_varlen(dim, seqlen, width, has_bias, silu_activation, itype):
    device = "cuda"
    rtol, atol = (3e-4, 1e-3) if itype == torch.float32 else (3e-3, 5e-3)
    if itype == torch.bfloat16:
        rtol, atol = 1e-2, 5e-2
    rtolw, atolw = (1e-3, 1e-3)
    # set seed
    torch.random.manual_seed(seqlen + dim + width)
    batch = 3
    seqlens = []
    for b in range(batch):
        nsplits = torch.randint(1, 5, (1,)).item()
        eos_pos = torch.randperm(seqlen - 1)[:nsplits].sort().values
        seqlens.append(torch.diff(torch.cat([torch.tensor([-1]), eos_pos, torch.tensor([seqlen - 1])])).tolist())
        assert sum(seqlens[-1]) == seqlen
        assert all(s > 0 for s in seqlens[-1])
    # Only support channel_last
    x = rearrange(
        torch.randn(batch, seqlen, 4096 + dim + 64, device=device, dtype=itype)[:, :, 4096:4096 + dim], "b s d -> b d s"
    ).requires_grad_()
    weight = torch.randn(dim, width, device=device, dtype=torch.float32, requires_grad=True)
    if has_bias:
        bias = torch.randn(dim, device=device, dtype=torch.float32, requires_grad=True)
    else:
        bias = None
    seq_idx = torch.stack([torch.cat([torch.full((s,), i, dtype=torch.int32, device=device) for i, s in enumerate(sl)], dim=0)
                           for sl in seqlens], dim=0)
    x_ref = x.detach().clone().requires_grad_()
    weight_ref = weight.detach().clone().requires_grad_()
    bias_ref = bias.detach().clone().requires_grad_() if bias is not None else None
    activation = None if not silu_activation else "silu"
    out = causal_conv1d_fn(x, weight, bias, seq_idx=seq_idx, activation=activation)
    out_ref = []
    for b in range(batch):
        out_ref_b = []
        for x_s in torch.split(x_ref[[b]], seqlens[b], dim=2):
            out_ref_b.append(causal_conv1d_ref(x_s, weight_ref, bias_ref, activation=activation))
        out_ref.append(torch.cat(out_ref_b, dim=2))
    out_ref = torch.cat(out_ref, dim=0)

    print(f"Output max diff: {(out - out_ref).abs().max().item()}")
    print(f"Output mean diff: {(out - out_ref).abs().mean().item()}")
    assert torch.allclose(out, out_ref, rtol=rtol, atol=atol)

    g = torch.randn_like(out)
    out_ref.backward(g)
    out.backward(g)

    print(f"dx max diff: {(x.grad - x_ref.grad).abs().max().item()}")
    print(f"dweight max diff: {(weight.grad - weight_ref.grad).abs().max().item()}")
    if has_bias:
        print(f"dbias max diff: {(bias.grad - bias_ref.grad).abs().max().item()}")

    assert torch.allclose(x.grad, x_ref.grad.to(dtype=itype), rtol=rtol, atol=atol)
    assert torch.allclose(weight.grad, weight_ref.grad, rtol=rtolw, atol=atolw)
    if has_bias:
        assert torch.allclose(bias.grad, bias_ref.grad, rtol=rtolw, atol=atolw)


def test_causal_conv1d_ref_varlen_initial_states():
    device = "cuda"
    rtol, atol = 3e-4, 1e-3
    torch.random.manual_seed(0)
    batch, dim, seqlen, width = 2, 8, 7, 4
    x = torch.randn(batch, dim, seqlen, device=device, dtype=torch.float32)
    weight = torch.randn(dim, width, device=device, dtype=torch.float32)
    bias = torch.randn(dim, device=device, dtype=torch.float32)
    initial_states = torch.randn(
        batch, dim, width - 1, device=device, dtype=torch.float32
    )
    seq_idx = torch.tensor(
        [[3, 5, 5, 5, 9, 9, 9], [4, 4, 6, 6, 6, 6, 8]],
        device=device,
        dtype=torch.int32,
    )

    out = causal_conv1d_ref(
        x,
        weight,
        bias,
        initial_states=initial_states,
        activation="silu",
        seq_idx=seq_idx,
    )
    out_ref = []
    for b, split_sizes in enumerate(([1, 3, 3], [2, 4, 1])):
        out_ref.append(
            torch.cat(
                [
                    causal_conv1d_ref(
                        x_s,
                        weight,
                        bias,
                        initial_states=initial_states[[b]] if i == 0 else None,
                        activation="silu",
                    )
                    for i, x_s in enumerate(
                        torch.split(x[[b]], split_sizes, dim=-1)
                    )
                ],
                dim=-1,
            )
        )
    out_ref = torch.cat(out_ref, dim=0)
    print(f"Output max diff: {(out - out_ref).abs().max().item()}")
    print(f"Output mean diff: {(out - out_ref).abs().mean().item()}")
    assert torch.allclose(out, out_ref, rtol=rtol, atol=atol)


@pytest.mark.parametrize("itype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("silu_activation", [False, True])
@pytest.mark.parametrize("has_bias", [False, True])
@pytest.mark.parametrize("width", [2, 3, 4])
@pytest.mark.parametrize("seqlen", [8, 151])
def test_causal_conv1d_varlen_initial_states(
    seqlen, width, has_bias, silu_activation, itype
):
    device = "cuda"
    rtol, atol = (3e-4, 1e-3) if itype == torch.float32 else (3e-3, 5e-3)
    if itype == torch.bfloat16:
        rtol, atol = 1e-2, 5e-2
    rtolw, atolw = 1e-3, 1e-3
    torch.random.manual_seed(seqlen + width)
    batch, dim = 2, 64
    x = (
        torch.randn(batch, seqlen, dim + 16, device=device, dtype=itype)[
            :, :, :dim
        ]
        .transpose(1, 2)
        .requires_grad_()
    )
    weight = torch.randn(
        dim, width, device=device, dtype=torch.float32, requires_grad=True
    )
    bias = (
        torch.randn(dim, device=device, dtype=torch.float32, requires_grad=True)
        if has_bias
        else None
    )
    initial_states = (
        torch.randn(batch, width - 1, dim, device=device, dtype=itype)
        .transpose(1, 2)
        .requires_grad_()
    )
    first_fragment_lengths = [max(1, width - 2), width]
    seq_idx = torch.stack(
        [
            torch.cat(
                [
                    torch.full(
                        (first_fragment_len,),
                        2 * b + 3,
                        device=device,
                        dtype=torch.int32,
                    ),
                    torch.full(
                        (seqlen - first_fragment_len,),
                        2 * b + 4,
                        device=device,
                        dtype=torch.int32,
                    ),
                ]
            )
            for b, first_fragment_len in enumerate(first_fragment_lengths)
        ]
    )

    x_ref = x.detach().clone().requires_grad_()
    weight_ref = weight.detach().clone().requires_grad_()
    bias_ref = bias.detach().clone().requires_grad_() if bias is not None else None
    initial_states_ref = initial_states.detach().clone().requires_grad_()
    activation = "silu" if silu_activation else None
    out = causal_conv1d_fn(
        x,
        weight,
        bias,
        seq_idx=seq_idx,
        initial_states=initial_states,
        activation=activation,
    )
    out_ref = causal_conv1d_ref(
        x_ref,
        weight_ref,
        bias_ref,
        initial_states=initial_states_ref,
        activation=activation,
        seq_idx=seq_idx,
    )
    print(f"Output max diff: {(out - out_ref).abs().max().item()}")
    print(f"Output mean diff: {(out - out_ref).abs().mean().item()}")
    assert torch.allclose(out, out_ref, rtol=rtol, atol=atol)

    g = torch.randn_like(out)
    out.backward(g)
    out_ref.backward(g)
    print(f"dx max diff: {(x.grad - x_ref.grad).abs().max().item()}")
    print(f"dweight max diff: {(weight.grad - weight_ref.grad).abs().max().item()}")
    if bias is not None:
        print(f"dbias max diff: {(bias.grad - bias_ref.grad).abs().max().item()}")
    print(f"dinitial_states max diff: {(initial_states.grad - initial_states_ref.grad).abs().max().item()}")

    assert torch.allclose(x.grad, x_ref.grad.to(dtype=itype), rtol=rtol, atol=atol)
    assert torch.allclose(weight.grad, weight_ref.grad, rtol=rtolw, atol=atolw)
    if bias is not None:
        assert torch.allclose(bias.grad, bias_ref.grad, rtol=rtolw, atol=atolw)
    assert torch.allclose(
        initial_states.grad,
        initial_states_ref.grad.to(dtype=itype),
        rtol=rtol,
        atol=atol,
    )

@pytest.mark.parametrize("itype", [torch.float32, torch.float16, torch.bfloat16])
# @pytest.mark.parametrize('itype', [torch.bfloat16])
@pytest.mark.parametrize("silu_activation", [False, True])
# @pytest.mark.parametrize('silu_activation', [True])
@pytest.mark.parametrize("has_bias", [False, True])
# @pytest.mark.parametrize('has_bias', [True])
@pytest.mark.parametrize("width", [2, 3, 4])
# @pytest.mark.parametrize('width', [4])
@pytest.mark.parametrize(
    "seqlen", [128, 256, 512, 1024]
)
# @pytest.mark.parametrize('seqlen', [128])
@pytest.mark.parametrize('dim', [64, 4096 + 32])
# @pytest.mark.parametrize('dim', [64])
def test_causal_conv1d_varlen_padding(dim, seqlen, width, has_bias, silu_activation, itype):
    device = "cuda"
    rtol, atol = (3e-4, 1e-3) if itype == torch.float32 else (3e-3, 5e-3)
    if itype == torch.bfloat16:
        rtol, atol = 1e-2, 5e-2
    rtolw, atolw = (1e-3, 1e-3)
    # set seed
    torch.random.manual_seed(seqlen + dim + width)
    batch = 3
    max_seqlen = seqlen

    # Generate sequences of varying lengths for each batch item, some shorter than max_seqlen
    true_seqlens = [torch.randint(max_seqlen // 2, max_seqlen + 1, (1,)).item() for _ in range(batch)]

    seqlens = []
    for b in range(batch):
        # Within each true sequence, we can have multiple sub-sequences
        nsplits = torch.randint(1, 4, (1,)).item()
        eos_pos = torch.randperm(true_seqlens[b] - 1)[:nsplits].sort().values
        sl = torch.diff(torch.cat([torch.tensor([-1]), eos_pos, torch.tensor([true_seqlens[b] - 1])])).tolist()
        seqlens.append(sl)
        assert sum(sl) == true_seqlens[b]
        assert all(s > 0 for s in sl)

    # Only support channel_last
    x = rearrange(
        torch.randn(batch, max_seqlen, 4096 + dim + 64, device=device, dtype=itype)[:, :, 4096:4096 + dim], "b s d -> b d s"
    ).requires_grad_()

    weight = torch.randn(dim, width, device=device, dtype=torch.float32, requires_grad=True)
    bias = torch.randn(dim, device=device, dtype=torch.float32, requires_grad=True) if has_bias else None

    # Construct seq_idx with -1 for padding
    seq_idx_list = []
    conv_batch_idx_counter = 0
    for b in range(batch):
        seq_idx_b = []
        for s in seqlens[b]:
            seq_idx_b.append(torch.full((s,), conv_batch_idx_counter, dtype=torch.int32, device=device))
            conv_batch_idx_counter += 1
        seq_idx_b = torch.cat(seq_idx_b, dim=0)
        # Add padding indices
        padding_len = max_seqlen - true_seqlens[b]
        assert padding_len > 0
        seq_idx_b = torch.cat([seq_idx_b, torch.full((padding_len,), -1, dtype=torch.int32, device=device)], dim=0)
        seq_idx_list.append(seq_idx_b)
    seq_idx = torch.stack(seq_idx_list, dim=0)

    x_ref = x.detach().clone()
    weight_ref = weight.detach().clone()
    bias_ref = bias.detach().clone() if bias is not None else None
    activation = "silu" if silu_activation else None

    # Run forward pass with padding
    out = causal_conv1d_fn(x, weight, bias, seq_idx=seq_idx, activation=activation)

    # Manual reference calculation
    out_ref = torch.zeros_like(x_ref)
    for b in range(batch):
        out_ref_b = []
        # We only process the true sequence part
        x_b_unpadded = x_ref[[b], :, :true_seqlens[b]]
        # Split into sub-sequences
        for x_s in torch.split(x_b_unpadded, seqlens[b], dim=2):
            out_ref_b.append(causal_conv1d_ref(x_s, weight_ref, bias_ref, activation=activation))
        out_ref[b, :, :true_seqlens[b]] = torch.cat(out_ref_b, dim=2)

    print(f"Output max diff: {(out - out_ref).abs().max().item()}")
    print(f"Output mean diff: {(out - out_ref).abs().mean().item()}")
    assert torch.allclose(out, out_ref, rtol=rtol, atol=atol)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("channel_last", [False, True])
def test_causal_conv1d_bwd_deterministic_reproducible(channel_last: bool, monkeypatch):
    monkeypatch.delenv("CAUSAL_CONV1D_DETERMINISTIC", raising=False)
    old = _set_torch_deterministic(True)
    try:
        runs = 5
        outs = [_conv1d_bwd_once(seed=123, channel_last=channel_last) for _ in range(runs)]
        dx0, dw0, db0 = outs[0]
        for i in range(1, runs):
            dx, dw, db = outs[i]
            assert _max_abs_diff(dx0, dx) == 0.0
            assert _max_abs_diff(dw0, dw) == 0.0
            assert _max_abs_diff(db0, db) == 0.0
    finally:
        torch.use_deterministic_algorithms(old)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("channel_last", [False, True])
def test_causal_conv1d_bwd_deterministic_close_to_default(channel_last: bool, monkeypatch):
    default_runs = 3
    monkeypatch.delenv("CAUSAL_CONV1D_DETERMINISTIC", raising=False)
    old = _set_torch_deterministic(True)
    try:
        dx_det, dw_det, db_det = _conv1d_bwd_once(seed=123, channel_last=channel_last)
        torch.use_deterministic_algorithms(False)
        for _ in range(default_runs):
            dx_def, dw_def, db_def = _conv1d_bwd_once(seed=123, channel_last=channel_last)
            assert torch.allclose(dx_det, dx_def, rtol=1e-2, atol=5e-2)
            assert torch.allclose(dw_det, dw_def, rtol=1e-3, atol=1e-3)
            assert torch.allclose(db_det, db_def, rtol=1e-3, atol=1e-3)
    finally:
        torch.use_deterministic_algorithms(old)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("channel_last", [False, True])
def test_causal_conv1d_bwd_default_mode_is_not_reproducible(channel_last: bool, monkeypatch):
    monkeypatch.delenv("CAUSAL_CONV1D_DETERMINISTIC", raising=False)
    old = _set_torch_deterministic(False)
    try:
        runs = 20
        dw0 = None
        db0 = None
        dx0 = None
        observed = False
        for _ in range(runs):
            dx, dw, db = _conv1d_bwd_once(seed=123, channel_last=channel_last)
            if dw0 is None:
                dx0, dw0, db0 = dx, dw, db
                continue
            if _max_abs_diff(dx0, dx) != 0.0 or _max_abs_diff(dw0, dw) != 0.0 or _max_abs_diff(db0, db) != 0.0:
                observed = True
                break
        if not observed:
            pytest.xfail("Did not observe nondeterminism in default mode (may be GPU/runtime dependent).")
    finally:
        torch.use_deterministic_algorithms(old)


def _require_free_gpu_memory(gib):
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    free, _ = torch.cuda.mem_get_info()
    if free < gib * 2**30:
        pytest.skip(f"needs {gib} GiB of free GPU memory, {free / 2**30:.1f} GiB free")


@pytest.mark.parametrize("channel_last", [False, True])
def test_causal_conv1d_large_offsets(channel_last, monkeypatch):
    # x is a view whose element offsets pass 2**32, as happens when x is a column slice of a
    # wide fused projection (time stride = projection width). Offsets computed in 32 bits wrap
    # and the kernel silently reads the wrong inputs. A large stride and a short sequence keep
    # the compute tiny; the allocation still has to exceed 2**32 elements (about 8 GiB in bf16).
    _require_free_gpu_memory(10)
    torch.random.manual_seed(0)
    device, itype, width = "cuda", torch.bfloat16, 4
    if channel_last:
        # Time stride 2**22: the L-chunk starting at row 1024 begins at offset 2**32. x starts a
        # few rows into the buffer so that a wrapped offset minus the (width - 1) rows the kernel
        # reads before a chunk still lies inside the allocation.
        dim, seqlen, row, pad = 64, 1088, 2**22, 4
        buf = torch.empty((pad + seqlen) * row, device=device, dtype=itype)
        x = buf.view(pad + seqlen, row)[pad:, :dim].t().unsqueeze(0)
        assert x.stride(1) == 1 and (seqlen - 1) * x.stride(2) >= 2**32
    else:
        # Channel stride 2**27: channel 32 begins at offset 2**32.
        dim, seqlen, row, pad = 33, 256, 2**27, 1
        buf = torch.empty((pad + dim) * row, device=device, dtype=itype)
        x = buf.view(pad + dim, row)[pad:, :seqlen].unsqueeze(0)
        assert x.stride(2) == 1 and (dim - 1) * x.stride(1) >= 2**32
    x.normal_()
    x_ref = x.transpose(1, 2).contiguous().transpose(1, 2) if channel_last else x.contiguous()
    assert x_ref.stride() != x.stride() and torch.equal(x_ref, x)
    weight = torch.randn(dim, width, device=device, dtype=torch.float32)
    bias = torch.randn(dim, device=device, dtype=torch.float32)
    dout = torch.randn_like(x_ref)
    monkeypatch.setenv("CAUSAL_CONV1D_DETERMINISTIC", "1")

    def run(inp):
        inp = inp.detach().requires_grad_()
        w = weight.detach().clone().requires_grad_()
        b = bias.detach().clone().requires_grad_()
        out = causal_conv1d_fn(inp, w, b, activation="silu")
        out.backward(dout)
        return out.detach(), inp.grad, w.grad, b.grad

    results, results_ref = run(x), run(x_ref)
    names = ["out", "dx", "dweight", "dbias"]
    differ = [name for name, a, b in zip(names, results, results_ref) if not torch.equal(a, b)]
    assert not differ, f"differ from the dense run: {differ}"


def test_causal_conv1d_varlen_states_large_offsets():
    # Same overflow in the Triton varlen-states kernel: rows * stride_x_seqlen is a signed
    # 32-bit product. A guard placed before x inside the same allocation catches the
    # wrapped (negative) offsets, so a broken kernel fails the comparison instead of faulting.
    _require_free_gpu_memory(10)
    torch.random.manual_seed(0)
    device, itype = "cuda", torch.bfloat16
    guard, total_tokens, dim, row, state_len = 2**31 + 2**20, 160, 64, 2**24, 4
    buf = torch.empty(guard + total_tokens * row, device=device, dtype=itype)
    buf[:guard].fill_(7.0)
    x = buf[guard:].view(total_tokens, row)[:, :dim]
    x.normal_()
    assert (total_tokens - 1) * x.stride(0) > 2**31 - 1
    cu_seqlens = torch.tensor([0, 100, total_tokens], device=device, dtype=torch.int32)
    states = causal_conv1d_varlen_states(x, cu_seqlens, state_len)
    states_ref = causal_conv1d_varlen_states_ref(x, cu_seqlens, state_len)
    assert torch.equal(states, states_ref)
