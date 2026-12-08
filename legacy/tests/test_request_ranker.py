import pytest
import torch

from src.models.request_ranker import RMSNorm, RequestUnifiedRanker


def make_model() -> RequestUnifiedRanker:
    torch.manual_seed(2026)
    return RequestUnifiedRanker(
        num_items=100,
        dense_dim=4,
        embedding_dim=8,
        model_dim=16,
        num_heads=4,
        history_layers=2,
        cross_layers=2,
        ffn_mult=2,
        history_max_len=8,
        dropout=0.0,
    )


def inputs():
    history = torch.tensor([[2, 3, 0, 0, 0], [4, 5, 6, 7, 8]])
    types = torch.tensor([[1, 2, 0, 0, 0], [1, 1, 2, 3, 1]])
    candidates = torch.tensor([[9, 10, 0], [11, 12, 13]])
    dense = torch.randn(2, 3, 4)
    gaps = torch.tensor([[0., 5., 0., 0., 0.], [0., 1., 10., 60., 300.]])
    return candidates, history, types, dense, candidates.ne(0), gaps


@pytest.mark.parametrize("training", [True, False])
def test_short_history_has_finite_scores_and_gradients(training: bool) -> None:
    model = make_model().train(training)
    batch = inputs()
    with torch.set_grad_enabled(training):
        out = model(*batch)
        assert all(value.shape == (2, 3) for value in out.values())
        assert all(torch.isfinite(value).all() for value in out.values())
        assert all(value[0, 2].item() == 0 for value in out.values())
        if training:
            sum(value[batch[-2]].square().mean() for value in out.values()).backward()
            assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())


def test_candidate_permutation_chunking_and_other_candidates_do_not_change_score() -> None:
    model = make_model().eval()
    candidates, history, types, dense, mask, gaps = inputs()
    permutation = torch.tensor([2, 0, 1])
    with torch.no_grad():
        full = model(candidates, history, types, dense, mask, gaps)
        encoded, history_mask = model.encode_history(history, types, gaps)
        single = model.score_candidates(candidates[:, :1], dense[:, :1], encoded, history_mask, mask[:, :1])
        shuffled = model(candidates[:, permutation], history, types, dense[:, permutation], mask[:, permutation], gaps)
        changed = candidates.clone()
        changed[:, 1] = 40
        changed_dense = dense.clone()
        changed_dense[:, 1] = 1000.0
        other = model(changed, history, types, changed_dense, mask, gaps)
    for task in full:
        torch.testing.assert_close(full[task][:, :1], single[task], atol=1e-6, rtol=1e-5)
        torch.testing.assert_close(full[task][:, permutation], shuffled[task], atol=1e-6, rtol=1e-5)
        torch.testing.assert_close(full[task][:, 0], other[task][:, 0], atol=1e-6, rtol=1e-5)


def test_history_encoder_is_causal_and_invariant_to_extra_right_padding() -> None:
    model = make_model().eval()
    history = torch.tensor([[2, 3, 4]])
    types = torch.tensor([[1, 2, 3]])
    gaps = torch.tensor([[0., 5., 60.]])
    changed = history.clone()
    changed[0, -1] = 20
    with torch.no_grad():
        original, _ = model.encode_history(history, types, gaps)
        changed_gaps = torch.tensor([[0., 5., 10000.]])
        perturbed, _ = model.encode_history(changed, types, changed_gaps)
        prefix, _ = model.encode_history(history[:, :2], types[:, :2], gaps[:, :2])
        padded, _ = model.encode_history(
            torch.tensor([[2, 3, 4, 0, 0]]), torch.tensor([[1, 2, 3, 0, 0]]),
            torch.tensor([[0., 5., 60., 99999., 1e12]]),
        )
    torch.testing.assert_close(original[:, :2], perturbed[:, :2], atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(original[:, :2], prefix, atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(original, padded[:, :3], atol=1e-6, rtol=1e-5)
    assert torch.count_nonzero(padded[:, 3:]) == 0


def test_padding_candidates_do_not_contribute_gradients() -> None:
    model = make_model()
    candidates, history, types, dense, mask, gaps = inputs()
    dense.requires_grad_(True)
    out = model(candidates, history, types, dense, mask, gaps)
    sum(value[mask].sum() for value in out.values()).backward()
    assert torch.count_nonzero(dense.grad[~mask]) == 0


def test_invalid_empty_or_left_padded_history_fails_clearly() -> None:
    model = make_model()
    with pytest.raises(ValueError, match="observed history"):
        model.encode_history(torch.zeros(1, 3, dtype=torch.long), torch.zeros(1, 3, dtype=torch.long))
    with pytest.raises(ValueError, match="right-padded"):
        model.encode_history(torch.tensor([[0, 2, 3]]), torch.tensor([[0, 1, 1]]))


def test_rmsnorm_uses_safe_reduction_for_half_precision() -> None:
    x = torch.full((2, 4), 10000.0, dtype=torch.float16, requires_grad=True)
    out = RMSNorm(4)(x)
    assert torch.isfinite(out).all()
    torch.testing.assert_close(out, torch.ones_like(out))
    out.float().sum().backward()
    assert torch.isfinite(x.grad).all()


def test_time_inputs_are_required_validated_and_affect_valid_states() -> None:
    model = make_model().eval()
    history = torch.tensor([[2, 3]])
    types = torch.tensor([[1, 2]])
    with pytest.raises(ValueError, match="history_time_gaps"):
        model.encode_history(history, types)
    for bad in (torch.tensor([[0., -1.]]), torch.tensor([[0., float("nan")]])):
        with pytest.raises(ValueError, match="finite and non-negative"):
            model.encode_history(history, types, bad)
    seen_buckets = []
    hook = model.time_embedding.register_forward_pre_hook(
        lambda module, args: seen_buckets.append(args[0].clone())
    )
    with torch.no_grad():
        short, _ = model.encode_history(history, types, torch.tensor([[0., 1.]]))
        long, _ = model.encode_history(history, types, torch.tensor([[0., 1e20]]))
    hook.remove()
    assert seen_buckets[0].tolist() == [[1, 2]]
    assert seen_buckets[1].tolist() == [[1, model.time_num_buckets - 1]]
    torch.testing.assert_close(short[:, :1], long[:, :1])
    assert not torch.allclose(short[:, 1], long[:, 1])


def test_autosplit_mixes_four_tokens_per_candidate_and_trains_every_slot() -> None:
    model = make_model()
    batch = inputs()
    shapes = []
    hook = model.candidate_tokenizer.feature_attention.register_forward_pre_hook(
        lambda module, args: shapes.append(tuple(args[0].shape))
    )
    output = model(*batch)
    sum(logits[batch[-2]].square().sum() for logits in output.values()).backward()
    hook.remove()
    assert shapes == [(2 * 3, 4, model.model_dim)]
    projection = model.candidate_tokenizer.projection
    last_linear = [module for module in projection.modules() if isinstance(module, torch.nn.Linear)][-1]
    gradients = last_linear.weight.grad.reshape(4, model.model_dim, -1)
    assert torch.isfinite(gradients).all()
    assert gradients.abs().sum(dim=(1, 2)).gt(0).all()
