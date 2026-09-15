"""Independent numerical checks for the executable compression backend."""
import pytest
torch = pytest.importorskip("torch")
pytest.importorskip("backpack")
from torch import nn
from collections import OrderedDict

from faircompressagent.experiments.engine import (
    exact_hessian, stable_lowest, power_of_two, select_weights, enforce,
    factorize, sparsify_factors, representation, stratified_scoring,
)
from faircompressagent.data import Sample


def test_exact_hessian_matches_independent_second_derivative_and_batching():
    torch.manual_seed(27)
    model = nn.Sequential(nn.Linear(2, 3), nn.Tanh(), nn.Linear(3, 2)).double().eval()
    x = torch.randn(5, 2, dtype=torch.float64)
    y = torch.tensor([0, 1, 0, 0, 1])
    names = ["0.weight", "2.weight"]
    loss = nn.functional.cross_entropy(model(x), y)
    params = dict(model.named_parameters())
    independent = {}
    for name in names:
        param = params[name]
        first = torch.autograd.grad(loss, param, create_graph=True, retain_graph=True)[0].reshape(-1)
        diagonal = [torch.autograd.grad(first[i], param, retain_graph=True)[0].reshape(-1)[i] for i in range(param.numel())]
        independent[name] = torch.stack(diagonal).reshape_as(param)
    full = exact_hessian(model, [(x, y)], names)
    chunked = exact_hessian(model, [(x[:2], y[:2]), (x[2:4], y[2:4]), (x[4:], y[4:])], names)
    for name in names:
        torch.testing.assert_close(full[name], independent[name], atol=1e-10, rtol=1e-9)
        torch.testing.assert_close(chunked[name], independent[name], atol=1e-10, rtol=1e-9)


def test_selection_ties_counts_zero_and_incremental_freezing():
    scores = torch.tensor([4., 0., 3., 1., 1.])
    assert stable_lowest(scores, torch.ones(5, dtype=torch.bool), 3).tolist() == [False, True, False, True, True]
    assert stable_lowest(torch.ones(5), torch.ones(5, dtype=torch.bool), 2).tolist() == [True, True, False, False, False]
    with pytest.raises(ValueError):
        stable_lowest(scores, torch.ones(5, dtype=torch.bool), 6)
    assert power_of_two(torch.tensor([0., -0.3, 0.7, 2.3])).tolist() == [0., -0.25, 0.5, 2.]
    model = nn.Sequential(nn.Linear(5, 2, bias=False))
    names = ["0.weight"]
    h = {0: {names[0]: torch.ones(2, 5)}, 1: {names[0]: torch.zeros(2, 5)}}
    rules = {}
    select_weights(model, h, names, "P", 0.2, 5/9, rules)
    select_weights(model, h, names, "P", 0.4, 5/9, rules)
    assert rules[names[0]]["pruned"].sum() == 4
    select_weights(model, h, names, "Q", 0.5, 5/9, rules)
    rule = rules[names[0]]
    assert rule["quantized"].sum() == 3  # Half of the six unmasked weights.
    original = model[0].weight.detach().clone()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9)
    for _ in range(2):
        optimizer.zero_grad()
        model(torch.ones(2, 5)).sum().backward()
        enforce(model, rules, optimizer)
        optimizer.step()
        enforce(model, rules, optimizer)
    torch.testing.assert_close(model[0].weight[rule["frozen"]], original[rule["frozen"]])


def test_factor_coordinates_tail_counts_absorption_and_forward():
    torch.manual_seed(1)
    model = nn.Sequential(OrderedDict(layer=nn.Linear(5, 4)))
    original = model.layer.weight.detach().clone()
    bias = model.layer.bias.detach().clone()
    info = factorize(model, ["layer"], rank=4)
    x = torch.randn(2, 5)
    torch.testing.assert_close(model(x), nn.functional.linear(x, original, bias), atol=2e-6, rtol=1e-5)
    h = {g: {f"layer.{side}.weight": torch.ones_like(getattr(model.layer, side).weight) * (1-g)
             for side in ("left", "right")} for g in (0, 1)}
    rules = {}
    records = sparsify_factors(model, h, info, 5/9, rules, sr=0.5, rr=0.5)
    assert [r["zeroed_weights"] for r in records] == [4, 4]
    assert list(model.layer._modules) == ["left", "right"]
    torch.testing.assert_close(model(x), nn.functional.linear(x, model.layer.right.weight @ model.layer.left.weight, bias))
    assert representation(model, rules)["inference_bytes"] == (5*4 + 4*4 + 4)*4


def test_stratified_scoring_covers_classes_and_excludes_unknown():
    samples = [Sample(str(i), i % 3, str(i % 3), (i // 15) % 2) for i in range(30)]
    samples.append(Sample("unknown", 0, "0", -1))
    result = stratified_scoring(samples, 4242, per_group=8)
    assert all(len(group) == 8 for group in result.values())
    assert all({s.target for s in group} == {0, 1, 2} for group in result.values())
    assert all(s.group == g for g, group in result.items() for s in group)
    assert result == stratified_scoring(samples, 4242, per_group=8)


def test_factor_checkpoint_reload(tmp_path, monkeypatch):
    from faircompressagent.experiments import engine
    from faircompressagent.experiments.protocol import Recipe
    torch.manual_seed(10)
    model = nn.Sequential(OrderedDict(layer=nn.Linear(5, 4)))
    baseline = __import__("copy").deepcopy(model)
    info = factorize(model, ["layer"], rank=3)
    h = {g: {f"layer.{side}.weight": torch.ones_like(getattr(model.layer, side).weight) * (1-g)
             for side in ("left", "right")} for g in (0, 1)}
    constraints = {}
    sparsify_factors(model, h, info, 5/9, constraints)
    path = tmp_path / "factor.pt"
    engine.save_model(path, model, constraints, Recipe(method="L", layers="A", strength="mild", beta=5/9), 4242)
    monkeypatch.setattr(engine, "base_model", lambda _: __import__("copy").deepcopy(baseline))
    restored, masks = engine.reload_model(path, "not-used")
    x = torch.randn(3, 5)
    torch.testing.assert_close(model(x), restored(x), atol=0, rtol=0)
    assert masks.keys() == constraints.keys()
    for name in masks:
        assert torch.equal(masks[name]["frozen"], constraints[name]["frozen"])
