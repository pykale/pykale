"""Contracts for Gaussian parameter averaging, barycenters, and hierarchical fusion."""

import math

import pytest
import torch

from kale.embed.multimodal_fusion import (
    expert_groups,
    hierarchical_experts,
    mean_of_experts,
    mixture_of_experts,
    ProductOfExperts,
    wasserstein_barycenter,
)


def test_mixture_averages_parameters_with_per_sample_weights_and_masks():
    mean = torch.tensor([[[2.0], [10.0]], [[6.0], [20.0]]])
    log_var = torch.tensor([[[0.0], [2.0]], [[4.0], [6.0]]])
    mask = torch.tensor([[True, True], [True, False]])
    weights = torch.tensor([[1.0, 1.0], [3.0, 5.0]])

    joint_mean, joint_log_var = mixture_of_experts(mean, log_var, mask, weights)

    torch.testing.assert_close(joint_mean, torch.tensor([[5.0], [10.0]]))
    torch.testing.assert_close(joint_log_var, torch.tensor([[3.0], [2.0]]))


def test_mean_of_experts_is_equal_weight_mixture():
    mean = torch.tensor([[[1.0]], [[3.0]], [[5.0]]])
    log_var = torch.tensor([[[-1.0]], [[0.0]], [[2.0]]])
    mask = torch.tensor([[1], [0], [1]])

    for got, expected in zip(mean_of_experts(mean, log_var, mask), mixture_of_experts(mean, log_var, mask)):
        torch.testing.assert_close(got, expected)
    torch.testing.assert_close(mean_of_experts(mean, log_var, mask)[0], torch.tensor([[3.0]]))


@pytest.mark.parametrize("fusion", [mixture_of_experts, mean_of_experts, wasserstein_barycenter])
def test_averaging_excludes_absent_nan_values_and_gradients(fusion):
    mean = torch.tensor([[[2.0]], [[float("nan")]]], requires_grad=True)
    log_var = torch.tensor([[[0.0]], [[float("nan")]]], requires_grad=True)
    mask = torch.tensor([[True], [False]])

    joint_mean, joint_log_var = fusion(mean, log_var, mask)
    (joint_mean + joint_log_var).sum().backward()

    torch.testing.assert_close(joint_mean, torch.tensor([[2.0]]))
    torch.testing.assert_close(joint_log_var, torch.zeros(1, 1))
    assert torch.equal(mean.grad[1], torch.zeros_like(mean.grad[1]))
    assert torch.equal(log_var.grad[1], torch.zeros_like(log_var.grad[1]))


@pytest.mark.parametrize("fusion", [mixture_of_experts, wasserstein_barycenter])
def test_averaging_zero_weight_expert_keeps_its_gradient(fusion):
    # A present expert with a zero weight still gets a gradient (#622). The fused mean Sum(w_i mu_i) / Sum(w_i) has
    # derivative mu_0 = 10 at weights [0, 1].
    mean = torch.tensor([[[10.0]], [[0.0]]])
    log_var = torch.zeros(2, 1, 1)
    weights = torch.tensor([0.0, 1.0], requires_grad=True)

    fused_mean, _ = fusion(mean, log_var, weights=weights)
    fused_mean.sum().backward()

    torch.testing.assert_close(fused_mean, torch.zeros_like(fused_mean))
    torch.testing.assert_close(weights.grad, torch.tensor([10.0, 0.0]))


@pytest.mark.parametrize(
    "fusion, expected_weight_grad",
    [(mixture_of_experts, math.log(9.0)), (wasserstein_barycenter, 4.0)],
)
def test_averaging_zero_weight_expert_keeps_log_variance_gradients(fusion, expected_weight_grad):
    mean = torch.zeros(2, 1, 1)
    log_var = torch.tensor([[[math.log(9.0)]], [[0.0]]], requires_grad=True)
    weights = torch.tensor([0.0, 1.0], requires_grad=True)

    _, fused_log_var = fusion(mean, log_var, weights=weights)
    fused_log_var.sum().backward()

    torch.testing.assert_close(fused_log_var, torch.zeros_like(fused_log_var))
    torch.testing.assert_close(weights.grad, torch.tensor([expected_weight_grad, 0.0]))
    torch.testing.assert_close(log_var.grad, torch.tensor([[[0.0]], [[1.0]]]))


@pytest.mark.parametrize("fusion", [mixture_of_experts, wasserstein_barycenter])
def test_averaging_keeps_zero_weight_expert_without_leaking_an_absent_nan(fusion):
    # The zero-weight present expert (index 0) keeps its gradient. The masked-absent NaN expert (index 2) reaches
    # neither the result nor its gradient.
    mean = torch.tensor([[[10.0]], [[0.0]], [[float("nan")]]], requires_grad=True)
    log_var = torch.zeros(3, 1, 1, requires_grad=True)
    mask = torch.tensor([[True], [True], [False]])
    weights = torch.tensor([0.0, 1.0, 1.0], requires_grad=True)

    fused_mean, fused_log_var = fusion(mean, log_var, mask, weights)
    (fused_mean + fused_log_var).sum().backward()

    assert torch.isfinite(fused_mean).all() and torch.isfinite(fused_log_var).all()
    assert torch.isfinite(weights.grad).all()
    assert weights.grad[0] != 0.0
    assert weights.grad[2] == 0.0
    assert torch.equal(mean.grad[2], torch.zeros_like(mean.grad[2]))


@pytest.mark.parametrize("fusion", [mixture_of_experts, wasserstein_barycenter])
@pytest.mark.parametrize("bad", [float("nan"), float("inf")])
@pytest.mark.parametrize("field", ["mean", "log_var"])
def test_averaging_ignores_non_finite_zero_weight_expert(fusion, bad, field):
    # A present expert with a zero weight and a non-finite parameter is replaced by constants, as before #622, so it
    # cannot turn the result or the weight gradient into NaN.
    mean = torch.tensor([[[0.0]], [[2.0]]])
    log_var = torch.zeros(2, 1, 1)
    (mean if field == "mean" else log_var)[0, 0, 0] = bad
    weights = torch.tensor([0.0, 1.0], requires_grad=True)

    fused_mean, fused_log_var = fusion(mean, log_var, weights=weights)
    (fused_mean + fused_log_var).sum().backward()

    torch.testing.assert_close(fused_mean, torch.full_like(fused_mean, 2.0))
    torch.testing.assert_close(fused_log_var, torch.zeros_like(fused_log_var))
    assert torch.isfinite(weights.grad).all()


def test_barycenter_zero_weight_expert_with_large_log_var_stays_finite():
    # exp(0.5 * 200) overflows float32. The zero-weight expert must not make the result 0 * inf = NaN.
    mean = torch.zeros(2, 1, 1)
    log_var = torch.tensor([[[200.0]], [[0.0]]])
    weights = torch.tensor([0.0, 1.0], requires_grad=True)

    _, fused_log_var = wasserstein_barycenter(mean, log_var, weights=weights)
    fused_log_var.sum().backward()

    torch.testing.assert_close(fused_log_var, torch.zeros_like(fused_log_var))
    assert torch.isfinite(weights.grad).all()
    assert weights.grad[0] > 0.0


def test_barycenter_zero_weight_gradient_stays_finite_with_a_tiny_total():
    # The zero-weight expert's derivative std_0 / total is about e^100, past float32's range. It must stay finite.
    log_var = torch.tensor([[[200.0]], [[120.0]], [[0.0]]])
    weights = torch.tensor([0.0, 1e-30, 1.0], requires_grad=True)

    _, fused_log_var = wasserstein_barycenter(torch.zeros(3, 1, 1), log_var, weights=weights)
    fused_log_var.sum().backward()

    expected = 2.0 * math.log1p(1e-30 * math.exp(60.0))
    torch.testing.assert_close(fused_log_var, torch.full_like(fused_log_var, expected))
    assert torch.isfinite(weights.grad).all()
    assert weights.grad[0] > 0.0


def test_barycenter_keeps_a_subnormal_total():
    # The first expert's term is about 1.2e-308, below float64's smallest normal number, and must not be dropped.
    log_var = torch.tensor([[[1418.0]], [[0.0]]], dtype=torch.float64)
    weights = torch.tensor([1e-310, 1.0], dtype=torch.float64, requires_grad=True)

    _, fused_log_var = wasserstein_barycenter(torch.zeros(2, 1, 1, dtype=torch.float64), log_var, weights=weights)
    fused_log_var.sum().backward()

    expected = 2.0 * math.log(1e-310 * math.exp(709.0) + 1.0)
    torch.testing.assert_close(fused_log_var, torch.full_like(fused_log_var, expected))
    assert torch.isfinite(weights.grad).all()


def test_barycenter_keeps_a_tiny_share_of_a_large_std():
    # A tiny share times a large std is still a positive term: 1.4e-45 * e^88 is about e^-15.3, next to e^-16.
    log_var = torch.tensor([[[176.0]], [[-32.0]]])
    weights = torch.tensor([1e-45, 1.0])

    _, fused_log_var = wasserstein_barycenter(torch.zeros(2, 1, 1), log_var, weights=weights)

    share = torch.tensor(1e-45).item()
    expected = 2.0 * math.log(share * math.exp(88.0) + math.exp(-16.0))
    torch.testing.assert_close(fused_log_var, torch.full_like(fused_log_var, expected))


def test_barycenter_log_var_gradient_stays_finite_with_a_subnormal_share():
    # The log-variance gradient is each expert's fraction of the total std, here about [0.02185, 0.97815].
    log_var = torch.tensor([[[1400.0]], [[-20.0]]], dtype=torch.float64, requires_grad=True)
    weights = torch.tensor([1e-310, 1.0], dtype=torch.float64)

    _, fused_log_var = wasserstein_barycenter(torch.zeros(2, 1, 1, dtype=torch.float64), log_var, weights=weights)
    fused_log_var.sum().backward()

    first = 1e-310 * math.exp(700.0)
    fraction = first / (first + math.exp(-10.0))
    expected = torch.tensor([fraction, 1.0 - fraction], dtype=torch.float64).reshape(2, 1, 1)
    torch.testing.assert_close(log_var.grad, expected)


def test_barycenter_propagates_nan_from_a_weighted_expert():
    # A positively weighted expert with a NaN log-variance must give NaN, not a confident floor value.
    log_var = torch.tensor([[[float("nan")]], [[0.0]]])
    mask = torch.ones(2, 1, dtype=torch.bool)

    _, fused_log_var = wasserstein_barycenter(torch.zeros(2, 1, 1), log_var, mask)

    assert torch.isnan(fused_log_var).all()


def test_barycenter_zero_std_experts_hit_the_floor():
    # Every weighted std is 0: the fused log-variance is the floor, with zero gradient.
    log_var = torch.full((2, 1, 1), float("-inf"), requires_grad=True)

    _, fused_log_var = wasserstein_barycenter(torch.zeros(2, 1, 1), log_var)
    fused_log_var.sum().backward()

    torch.testing.assert_close(fused_log_var, torch.full_like(fused_log_var, 2.0 * math.log(1e-8)))
    assert torch.equal(log_var.grad, torch.zeros_like(log_var.grad))


@pytest.mark.parametrize("fusion", [mixture_of_experts, wasserstein_barycenter])
def test_averaging_zero_effective_weight_falls_back_to_equal_share(fusion):
    mean = torch.tensor([[[2.0]], [[6.0]]])
    log_var = torch.zeros_like(mean)
    mask = torch.zeros(2, 1, dtype=torch.bool)

    for weights in (None, torch.zeros(2)):
        joint_mean, joint_log_var = fusion(mean, log_var, mask, weights)
        torch.testing.assert_close(joint_mean, torch.tensor([[4.0]]))
        torch.testing.assert_close(joint_log_var, torch.zeros(1, 1))


@pytest.mark.parametrize("fusion", [mixture_of_experts, wasserstein_barycenter])
@pytest.mark.parametrize(
    "large_weights, relative_weights",
    [
        (torch.tensor([3e38, 3e38]), torch.ones(2)),
        (
            torch.tensor([[1e300, 1e308], [3e300, 1e308]], dtype=torch.float64),
            torch.tensor([[1.0, 1.0], [3.0, 1.0]]),
        ),
    ],
)
def test_averaging_is_invariant_to_large_relative_weight_scales(fusion, large_weights, relative_weights):
    mean = torch.tensor([[[2.0], [1.0]], [[6.0], [5.0]]])
    log_var = torch.tensor([[[0.0], [0.0]], [[math.log(9.0)], [math.log(9.0)]]])

    actual = fusion(mean, log_var, weights=large_weights)
    expected = fusion(mean, log_var, weights=relative_weights)

    for got, want in zip(actual, expected):
        assert torch.isfinite(got).all()
        torch.testing.assert_close(got, want)


def test_mixture_accepts_expert_weights_and_rejects_invalid_weights():
    mean = torch.tensor([[[1.0]], [[5.0]]])
    log_var = torch.zeros_like(mean)
    torch.testing.assert_close(
        mixture_of_experts(mean, log_var, weights=torch.tensor([1.0, 3.0]))[0], torch.tensor([[4.0]])
    )

    for weights in (torch.ones(3), torch.tensor([-1.0, 1.0]), torch.tensor([float("nan"), 1.0])):
        with pytest.raises(ValueError, match="weights"):
            mixture_of_experts(mean, log_var, weights=weights)

    with pytest.raises(ValueError, match="weights"):
        mixture_of_experts(mean.expand(-1, 2, -1), log_var.expand(-1, 2, -1), weights=torch.ones(2, 1))


def test_barycenter_averages_standard_deviations():
    mean = torch.tensor([[[1.0]], [[5.0]]])
    log_var = torch.tensor([[[0.0]], [[math.log(9.0)]]])

    joint_mean, joint_log_var = wasserstein_barycenter(mean, log_var)

    torch.testing.assert_close(joint_mean, torch.tensor([[3.0]]))
    assert torch.exp(joint_log_var).item() == pytest.approx(4.0, abs=1e-5)


@pytest.mark.parametrize("fusion", [mixture_of_experts, wasserstein_barycenter])
def test_averaging_extreme_weights_and_small_variances_have_finite_gradients(fusion):
    mean = torch.tensor([[[1.0]], [[5.0]], [[9.0]]], requires_grad=True)
    log_var = torch.tensor([[[-30.0]], [[30.0]], [[-30.0]]], requires_grad=True)
    weights = torch.tensor([0.0, 1e-12, 1e12])

    joint_mean, joint_log_var = fusion(mean, log_var, weights=weights)
    (joint_mean + joint_log_var).sum().backward()

    torch.testing.assert_close(joint_mean, torch.tensor([[9.0]]))
    torch.testing.assert_close(joint_log_var, torch.tensor([[-30.0]]))
    assert torch.isfinite(mean.grad).all()
    assert torch.isfinite(log_var.grad).all()
    assert torch.equal(mean.grad[0], torch.zeros_like(mean.grad[0]))
    assert torch.equal(log_var.grad[0], torch.zeros_like(log_var.grad[0]))


def test_expert_groups_keep_every_expert_and_preserve_order():
    groups = expert_groups(13, 4)
    assert [len(group) for group in groups] == [4, 3, 3, 3]
    assert [index for group in groups for index in group] == list(range(13))
    assert expert_groups(3, 10) == [[0], [1], [2]]


@pytest.mark.parametrize("num_experts,num_groups", [(0, 2), (3, 0)])
def test_expert_groups_reject_invalid_counts(num_experts, num_groups):
    with pytest.raises(ValueError, match="positive"):
        expert_groups(num_experts, num_groups)


@pytest.mark.parametrize(
    "num_experts,num_groups",
    [(True, 2), (3, True), (2.0, 2), (3, 2.0)],
)
def test_expert_groups_reject_non_integer_counts(num_experts, num_groups):
    with pytest.raises(TypeError, match="must be an integer"):
        expert_groups(num_experts, num_groups)


def test_hierarchical_degenerate_groupings_match_product_and_mean():
    mean = torch.tensor([[[1.0]], [[3.0]], [[5.0]]])
    log_var = torch.zeros_like(mean)

    for got, expected in zip(hierarchical_experts(mean, log_var, num_groups=1), ProductOfExperts()(mean, log_var)):
        torch.testing.assert_close(got, expected)
    for got, expected in zip(hierarchical_experts(mean, log_var, num_groups=3), mean_of_experts(mean, log_var)):
        torch.testing.assert_close(got, expected, atol=1e-6, rtol=0)


def test_hierarchical_excludes_empty_groups_for_each_sample():
    mean = torch.tensor([[[1.0], [2.0]], [[3.0], [4.0]], [[9.0], [8.0]], [[11.0], [10.0]]])
    log_var = torch.zeros_like(mean)
    mask = torch.tensor([[1, 0], [1, 0], [0, 1], [0, 1]], dtype=torch.bool)

    joint_mean, joint_log_var = hierarchical_experts(mean, log_var, mask, num_groups=2)
    first = ProductOfExperts()(mean[:2, :1], log_var[:2, :1])
    second = ProductOfExperts()(mean[2:, 1:], log_var[2:, 1:])

    torch.testing.assert_close(joint_mean[0], first[0][0], atol=1e-5, rtol=0)
    torch.testing.assert_close(joint_log_var[0], first[1][0], atol=1e-5, rtol=0)
    torch.testing.assert_close(joint_mean[1], second[0][0], atol=1e-5, rtol=0)
    torch.testing.assert_close(joint_log_var[1], second[1][0], atol=1e-5, rtol=0)


def test_hierarchical_absent_experts_have_zero_gradient():
    mean = torch.tensor([[[1.0]], [[3.0]], [[9.0]], [[11.0]]], requires_grad=True)
    log_var = torch.zeros_like(mean, requires_grad=True)
    mask = torch.tensor([[True], [False], [True], [False]])

    joint_mean, joint_log_var = hierarchical_experts(mean, log_var, mask, num_groups=2)
    (joint_mean + joint_log_var).sum().backward()

    assert torch.equal(mean.grad[~mask], torch.zeros_like(mean.grad[~mask]))
    assert torch.equal(log_var.grad[~mask], torch.zeros_like(log_var.grad[~mask]))


def test_hierarchical_all_missing_is_finite_without_implicit_prior():
    mean = torch.tensor([[[100.0]], [[-100.0]], [[50.0]], [[-50.0]]])
    log_var = torch.zeros_like(mean)

    joint_mean, joint_log_var = hierarchical_experts(mean, log_var, torch.zeros(4, 1), num_groups=2)

    torch.testing.assert_close(joint_mean, torch.zeros(1, 1))
    assert torch.isfinite(joint_log_var).all()
    assert joint_log_var.item() > 10.0


@pytest.mark.parametrize("fusion", [mixture_of_experts, mean_of_experts, wasserstein_barycenter, hierarchical_experts])
def test_gaussian_fusions_validate_shapes_and_mask(fusion):
    mean = torch.zeros(2, 1, 1)
    with pytest.raises(ValueError, match="same nonempty"):
        fusion(mean, torch.zeros(2, 1, 2))
    with pytest.raises(ValueError, match="mask"):
        fusion(mean, mean, torch.ones(1, 1))
    with pytest.raises(ValueError, match="zero or one"):
        fusion(mean, mean, torch.tensor([[0.5], [1.0]]))


@pytest.mark.parametrize("fusion", [mixture_of_experts, mean_of_experts, wasserstein_barycenter, hierarchical_experts])
def test_gaussian_fusions_reject_invalid_tensor_types(fusion):
    mean = torch.zeros(2, 1, 1)
    with pytest.raises(TypeError, match="must be tensors"):
        fusion(mean.tolist(), mean)
    with pytest.raises(TypeError, match="same floating dtype"):
        fusion(mean, mean.double())
    with pytest.raises(TypeError, match="same floating dtype"):
        fusion(mean.long(), mean.long())
    with pytest.raises(ValueError, match="share a device"):
        fusion(mean, torch.empty_like(mean, device="meta"))
    with pytest.raises(TypeError, match="mask must be a tensor"):
        fusion(mean, mean, [[1], [1]])


@pytest.mark.parametrize("fusion", [mixture_of_experts, wasserstein_barycenter])
def test_averaging_rejects_non_tensor_weights(fusion):
    mean = torch.zeros(2, 1, 1)
    with pytest.raises(TypeError, match="weights must be a tensor"):
        fusion(mean, mean, weights=[1.0, 1.0])


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64])
def test_averaging_preserves_dtype(dtype):
    mean = torch.tensor([[[2.0]], [[6.0]]], dtype=dtype)
    log_var = torch.zeros_like(mean)
    for fusion in (mixture_of_experts, wasserstein_barycenter):
        joint_mean, joint_log_var = fusion(mean, log_var)
        assert joint_mean.dtype == dtype
        assert joint_log_var.dtype == dtype
        assert torch.isfinite(joint_mean).all()
        assert torch.isfinite(joint_log_var).all()


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64])
def test_hierarchical_matches_at_least_float32_computation(dtype):
    mean = torch.tensor([[[1.0], [2.0], [5.0]], [[3.0], [4.0], [6.0]], [[9.0], [8.0], [7.0]], [[11.0], [10.0], [8.0]]])
    log_var = torch.tensor(
        [[[0.0], [1.0], [0.0]], [[-1.0], [0.5], [0.0]], [[0.5], [0.0], [0.0]], [[1.0], [-0.5], [0.0]]]
    )
    # The last sample has no present expert, so it relies on at least float32 for absent experts.
    mask = torch.tensor([[1, 0, 0], [1, 1, 0], [0, 0, 0], [0, 1, 0]], dtype=torch.bool)
    compute_dtype = torch.promote_types(dtype, torch.float32)

    joint_mean, joint_log_var = hierarchical_experts(mean.to(dtype), log_var.to(dtype), mask, num_groups=2)
    expected_mean, expected_log_var = hierarchical_experts(
        mean.to(compute_dtype), log_var.to(compute_dtype), mask, num_groups=2
    )

    assert joint_mean.dtype == dtype
    assert joint_log_var.dtype == dtype
    torch.testing.assert_close(joint_mean.to(compute_dtype), expected_mean, atol=5e-2, rtol=1e-2)
    torch.testing.assert_close(joint_log_var.to(compute_dtype), expected_log_var, atol=5e-2, rtol=1e-2)
