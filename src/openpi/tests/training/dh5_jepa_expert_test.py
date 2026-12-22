import numpy as np
import pytest
import torch

from openpi.models.pi0_config import Pi0Config
from openpi.models_pytorch.pi0_pytorch import PI0Pytorch
from openpi.training import dh5_jepa_expert
from openpi.training.dh5_fast_slow import HORIZON_NS
from openpi.training.dh5_fast_slow import action_chunk
from openpi.training.dh5_jepa_expert import JointPolicy
from openpi.training.dh5_jepa_expert import expert_parameters


def test_measured_chunk_and_single_step_agree():
    times = np.arange(4) * HORIZON_NS
    state = np.arange(28).reshape(4, 7).astype(np.float32)
    state[0, 3], state[1, 3] = 3.1, -3.1
    chunk, valid = action_chunk(times, times, state, 2)
    single, single_valid = action_chunk(times, times, state, 1)
    np.testing.assert_array_equal(valid, [True, True, False, False])
    np.testing.assert_array_equal(single_valid, [True, True, True, False])
    np.testing.assert_allclose(chunk[:, 0], single)
    np.testing.assert_allclose(chunk[0, :, 0], [7, 14])
    np.testing.assert_allclose(chunk[0, :, 6], [13, 20])
    assert 0 < chunk[0, 0, 3] < 0.1


@pytest.mark.parametrize("pi05", [True, False])
def test_expert_selection_excludes_vlm(pi05):
    with torch.device("meta"):
        pi = PI0Pytorch(Pi0Config(is_lora=False, pi05=pi05))
    params = set(expert_parameters(pi))
    assert sum(p.numel() for p in params) == (427932672 if pi05 else 311464960)
    assert params == {
        p for name, p in pi.llm.named_parameters() if name.split(".")[-2] == "1" or ".1.ada_modulation." in name
    }


@pytest.mark.parametrize(("pi05", "enabled"), [(False, True), (True, True), (True, False)])
def test_state_projection_source(pi05, enabled):
    with torch.device("meta"):
        pi = PI0Pytorch(Pi0Config(pi05=pi05, is_lora=False))
        policy = JointPolicy(pi, add_pi05_state_projection=enabled)
    assert hasattr(pi, "state_proj") is (not pi05)
    assert (policy.state_proj is not None) is (pi05 and enabled)
    if policy.state_proj is not None:
        assert policy.state_proj.weight.shape == (1024, 7)


@pytest.mark.parametrize(("pi05", "enabled"), [(True, False), (True, True), (False, True)])
def test_optional_discrete_state(pi05, enabled, monkeypatch):
    class Tokenizer:
        def tokenize(self, prompt, row):
            return np.array([1, 0 if row is None else int(row[0])]), np.ones(2, dtype=bool)

    monkeypatch.setattr(dh5_jepa_expert, "PaligemmaTokenizer", lambda _: Tokenizer())
    config = Pi0Config(pi05=pi05, discrete_state_input=enabled)
    tokens, mask = dh5_jepa_expert.tokenize_episode(config, "move", torch.tensor([[1.0], [2.0]]))
    assert mask.all()
    assert tokens[:, 1].tolist() == ([1, 2] if pi05 and enabled else [0, 0])
