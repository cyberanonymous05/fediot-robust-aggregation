"""Deterministic torch state for the tests. The toy-model tests (test_cva, test_cvat, test_cva_theory) build their model from torch's
global random generator and assert borderline gate decisions, so their outcome depended on which tests had run before them.
Every test now starts from PyTorch's default seed with one thread."""
import os

import pytest
import torch

torch.set_num_threads(1)
DEFAULT_SEED = int(os.environ.get("FEDQ_TEST_SEED", 67280421310721))     # default: torch.initial_seed() of a fresh process


@pytest.fixture(autouse=True)
def _fixed_torch_state():
    torch.manual_seed(DEFAULT_SEED)
    yield
