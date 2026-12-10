import copy
import pytest
import torch
from torch import nn

from vggt_tactile_vla import ModelConfig, InteractionModel
from vggt_tactile_vla.data.cached_dataset import interaction_forward
from vggt_tactile_vla.data.synthetic import synthetic_batch
from vggt_tactile_vla.models.reference_policy import ReferenceActionHead
from vggt_tactile_vla.models.vggt_backbone import FrozenVGGTFeatures


@pytest.fixture(params=[(23,), (4, 11, 17, 23)], ids=["h23", "multilayer"])
def setup(request):
    torch.manual_seed(4)
    torch.set_num_threads(2)
    c = ModelConfig(feature_dim=24, hidden_dim=16, vla_dim=32, num_heads=4,
                    scene_tokens=4, finger_layers=1, feature_layers=request.param)
    return InteractionModel(c), synthetic_batch(c)


def test_action_gradient_reaches_visual_force_and_fusion(setup):
    model, batch = setup
    batch["features"].requires_grad_()
    batch["force"].requires_grad_()
    out = interaction_forward(model, batch)
    assert out["vla_tokens"].shape == (2, 15, 32)
    assert out["attention_maps"].shape == (2, 5, 2, 4, 4)
    mass = out["attention_maps"].flatten(2).sum(-1) + out["null_attention"]
    torch.testing.assert_close(mass, torch.ones_like(mass))
    head = ReferenceActionHead(32, 24, 7, 3, hidden_dim=16, heads=4)
    prediction = head(out["vla_tokens"], batch["language_tokens"])
    nn.functional.mse_loss(prediction, batch["action_chunk"]).backward()
    for tensor in (batch["features"], batch["force"]):
        assert tensor.grad is not None and torch.isfinite(tensor.grad).all()
        assert tensor.grad.abs().sum() > 0
    if len(model.config.feature_layers) > 1:
        # 每一层都必须参与动作训练，不能悄悄只读取最后一层。
        for index in range(4):
            assert batch["features"].grad[..., index, :].abs().sum() > 0
            assert model.visual_projection.projections[index][1].weight.grad.abs().sum() > 0
    for module in (model.local_fusion, model.finger_fusion):
        assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in module.parameters())


def test_all_visual_invalid_uses_null_without_nan(setup):
    model, batch = setup
    batch["feature_valid"].zero_()
    batch["features"].fill_(float("nan"))
    out = interaction_forward(model, batch)
    assert torch.isfinite(out["vla_tokens"]).all()
    assert out["attention_maps"].count_nonzero() == 0
    torch.testing.assert_close(out["null_attention"], torch.ones(2, 5))


def test_out_of_frame_falls_back_to_unbiased_reading(setup):
    model, batch = setup
    batch["position"][..., 2] = -1
    guided = interaction_forward(model, batch)
    assert not guided["projection_in_frame"].any()
    model.config.use_projection = False
    unguided = interaction_forward(model, batch)
    torch.testing.assert_close(guided["vla_tokens"], unguided["vla_tokens"])


def test_projection_switch_changes_attention_with_identical_weights(setup):
    model, batch = setup
    guided = interaction_forward(model, batch)
    model.config.use_projection = False
    unguided = interaction_forward(model, batch)
    assert not torch.allclose(guided["attention_maps"], unguided["attention_maps"])


def test_tactile_ablation_disables_force_input_only(setup):
    model, batch = setup
    model.config.use_tactile = False
    first = interaction_forward(model, batch)
    batch["force"] = torch.randn_like(batch["force"]) * 100
    second = interaction_forward(model, batch)
    torch.testing.assert_close(first["vla_tokens"], second["vla_tokens"])


def test_state_dict_roundtrip(setup):
    model, batch = setup
    restored = InteractionModel(copy.deepcopy(model.config))
    restored.load_state_dict(model.state_dict())
    torch.testing.assert_close(interaction_forward(model, batch)["vla_tokens"],
                               interaction_forward(restored, batch)["vla_tokens"])


@pytest.mark.parametrize("layer_ids", [(23,), (4, 11, 17, 23)])
@pytest.mark.parametrize("views", [2, 3])
def test_vggt_wrapper_never_calls_heads_and_stays_frozen(layer_ids, views):
    class Aggregator(nn.Module):
        patch_size = 14

        def __init__(self):
            super().__init__()
            self.weight = nn.Parameter(torch.ones(1))

        def forward(self, images):
            b, v = images.shape[:2]
            layers = [None] * 24
            for index in (4, 11, 17, 23):
                layers[index] = torch.ones(b, v, 9, 24) * self.weight * index
            return layers, 5

    class FakeVGGT(nn.Module):
        def __init__(self):
            super().__init__()
            self.aggregator = Aggregator()

        def forward(self, *args):
            raise AssertionError("full VGGT forward must not be called")

    wrapper = FrozenVGGTFeatures(FakeVGGT(), layers=layer_ids).train()
    patches, grid = wrapper(torch.zeros(1, views, 3, 28, 28))
    assert grid == (2, 2)
    if len(layer_ids) == 1:
        assert patches.shape == (1, views, 4, 24)
        assert (patches == 23).all()
    else:
        assert patches.shape == (1, views, 4, 4, 24)
        for i, layer in enumerate(layer_ids):
            assert (patches[..., i, :] == layer).all()
    assert not wrapper.aggregator.training
    assert not patches.requires_grad
    assert all(not p.requires_grad for p in wrapper.parameters())


def test_reject_wrong_cached_layer_order(setup):
    model, batch = setup
    batch["feature_layers"] = batch["feature_layers"].clone()
    batch["feature_layers"][:, 0] = 0
    with pytest.raises(ValueError, match="feature_layers"):
        interaction_forward(model, batch)
