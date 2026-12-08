"""export/pt2e.py: the calibration passes run through a prepared PT2E model."""
from types import SimpleNamespace

import pytest
import torch

from _helpers.model_factory import FAMILIES
from transformersurgeon.export import calibrate_pt2e_observers

CACHE = 16


class _Recorder(torch.nn.Module):
    """Stands in for a prepared decoder with a mutable KV cache: records the token and position of each step."""

    def __init__(self):
        super().__init__()
        self.register_buffer("key_cache", torch.zeros(CACHE))
        self.steps = []

    def forward(self, input_ids, pos):
        self.key_cache[pos] = 1.0
        self.steps.append((int(input_ids), int(pos)))
        return input_ids


def test_a_model_folder_without_a_tokenizer_calibrates_on_random_tokens(tmp_path):
    """transformers 5 loads a folder without tokenizer files (a model saved with save_pretrained alone) as a
    tokenizer that encodes every built-in sentence to no token. Those empty sequences ran no calibration pass at all:
    no activation observer got a range, so QNN programs computed garbage and 4-bit block-quantised (LPBQ) weights
    failed in convert_pt2e."""
    model = FAMILIES["qwen2"].build()
    model.save_pretrained(tmp_path)  # config and weights only
    model_config = type(model).from_pretrained(tmp_path).config
    assert model_config._name_or_path == str(tmp_path)

    prepared = _Recorder()
    with pytest.warns(UserWarning, match="no tokens from the tokenizer"):
        calibrate_pt2e_observers(prepared, model_config, SimpleNamespace(max_seq_len=CACHE))
    assert len(prepared.steps) == 32
    assert all(0 <= token < model_config.vocab_size and 0 <= pos < CACHE for token, pos in prepared.steps)
    assert not prepared.key_cache.any()  # handed back empty, as after real-text passes


def test_token_sequences_decode_from_position_zero_and_empty_ones_are_skipped():
    prepared = _Recorder()
    config = SimpleNamespace(max_seq_len=CACHE, calibration_token_ids=[[5, 6, 7], [], [9]])
    calibrate_pt2e_observers(prepared, None, config)
    assert prepared.steps == [(5, 0), (6, 1), (7, 2), (9, 0)]
    assert not prepared.key_cache.any()

    prepared = _Recorder()
    with pytest.warns(UserWarning, match="no tokens from calibration_token_ids"):
        calibrate_pt2e_observers(prepared, None, SimpleNamespace(max_seq_len=CACHE, calibration_token_ids=[[]]))
    assert len(prepared.steps) == 32
