"""The gated head: exact cancellation and detection that ignores other negation words."""

import pytest
import torch
from korean_decision.cancellation import train_head
from korean_decision.gated_head import GatedHead, gated_loss


# Mengganti detektor agar token yang dipilih pasti dianggap negasi.
def force(head, count):
    head.negation.forward = lambda x: torch.where(torch.arange(x.shape[1]) < count, 50.0, -50.0)[None, :, None].expand(len(x), -1, 1)
    return head


# Relevansi suatu negasi tidak berubah ketika isi negasi lain berubah; versi terbuka berubah.
@pytest.mark.parametrize("kind,same", [("cancel", True), ("cancel_open", False)])
def test_negators_do_not_see_each_other(kind, same):
    torch.manual_seed(0)
    head, mask = force(GatedHead(8, kind, 8), 2), torch.ones(1, 5, dtype=torch.bool)
    first = torch.randn(1, 5, 8)
    second = first.clone()
    second[0, 1] = torch.randn(8) * 5
    a, b = head(first, mask)[2][0, 0], head(second, mask)[2][0, 0]
    assert torch.isclose(a, b, atol=1e-5) == same


# Dua negasi relevan yang pasti mengembalikan logit isi secara tepat; padding tidak berpengaruh.
def test_exact_cancellation():
    torch.manual_seed(0)
    head, features = GatedHead(8, "cancel", 8), torch.randn(1, 6, 8)
    head.relevance.forward = lambda x: torch.full((*x.shape[:-1], 1), 50.0)
    mask = torch.tensor([[True] * 5 + [False]])
    logit, _, q = force(head, 2)(features, mask)
    assert torch.allclose(q[0, :2], torch.ones(2)) and q[0, 5] == 0
    features[0, 5] = 100.0
    assert torch.allclose(head(features, mask)[0], logit)
    head.relevance.forward = lambda x: torch.where(torch.arange(6) < 1, 50.0, -50.0)[None, :, None]
    assert torch.allclose(head(features, mask)[0], -logit, atol=1e-4)


# Semua jenis dapat dilatih dan ukurannya sebanding.
def test_kinds_train():
    sizes = {k: sum(p.numel() for p in GatedHead(1024, k).parameters()) for k in ("ordinary", "learned", "product", "cancel")}
    assert max(sizes.values()) / min(sizes.values()) < 1.03
    torch.manual_seed(0)
    features, targets = torch.randn(64, 5, 8), torch.zeros(64, 5)
    targets[::2, 1] = 2
    targets[1::4, 2] = 1
    features[..., 0] = targets * 4
    data = [features, torch.ones(64, 5, dtype=torch.bool), targets, 1 - (targets == 2).sum(1).float()]
    config = dict(epochs=40, patience=10, batch_size=16, weight_decay=0.01, label_weight=1.0)
    for kind in sizes:
        head, _ = train_head(data, data, kind, 0.003, 0, config, GatedHead, gated_loss)
        assert ((head(*data[:2])[0] > 0) == (data[3] > 0.5)).float().mean() > 0.9
