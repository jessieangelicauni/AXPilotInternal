import pytest
import torch


# Menjaga seed dan thread CPU agar tes dapat diulang.
@pytest.fixture(autouse=True)
def deterministic_cpu():
    torch.set_num_threads(1)
    torch.manual_seed(123)


# Membuat pengaturan Qwen kecil untuk tes training.
@pytest.fixture
def config():
    from test_qwen import small_qwen_config

    return small_qwen_config()
