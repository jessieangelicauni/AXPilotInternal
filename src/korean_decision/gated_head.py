"""Sign-product head whose negation words are detected without seeing one another."""

import torch
import torch.nn.functional as F
from torch import nn


class GatedHead(nn.Module):
    """q = P(token is a negation word) x P(it concerns the event asked about).

    A detector that sees the whole text can learn "only one negation is ever relevant" from training
    texts without double negation. Here the relevance of a token is judged from context in which all
    detected negation words are hidden, so each flip is decided on its own and the signs multiply.
    """

    # Semua jenis memakai detektor yang sama; hanya cara menggabungkan hasilnya yang berbeda.
    def __init__(self, size, kind, width=64):
        super().__init__()
        self.kind, self.width = kind, width
        self.norm, self.project = nn.LayerNorm(size), nn.Linear(size, width)
        self.negation, self.attend = nn.Linear(width, 1), nn.Linear(width, 1)
        self.query, self.key, self.value = (nn.Linear(width, width) for _ in range(3))
        self.relevance = nn.Sequential(nn.Linear(2 * width, width), nn.GELU(), nn.Linear(width, 1))
        inputs = 2 * width + 1 if kind == "learned" else width
        hidden = width if kind == "learned" else 2 * width
        outputs = 8 if kind == "product" else 1
        self.decide = nn.Sequential(nn.Linear(inputs, hidden), nn.GELU(), nn.Linear(hidden, outputs))
        if kind == "product":
            self.strength = nn.Parameter(torch.randn(outputs))

    # Mengembalikan logit jawaban, logit kata negasi, dan peluang pembalikan q per token.
    def forward(self, features, mask):
        token = F.gelu(self.project(self.norm(features.float())))
        negation = self.negation(token).squeeze(-1)
        visible = torch.zeros_like(negation).masked_fill(~mask, -1e4)
        if self.kind != "cancel_open":
            # Kata negasi disembunyikan; gradien tidak boleh mengubah detektor lewat jalur ini.
            visible = visible + torch.log(1 - negation.sigmoid().detach() + 1e-6)
        score = self.query(token) @ self.key(token).transpose(1, 2) / self.width**0.5
        context = (score + visible[:, None]).softmax(-1) @ self.value(token)
        relevance = self.relevance(torch.cat([token, context], -1)).squeeze(-1)
        q = negation.sigmoid() * relevance.sigmoid() * mask
        # Head biasa boleh melihat semua token; isi untuk hasil kali tidak memuat kata negasi.
        sees_all = self.kind in ("ordinary", "learned")
        weight = self.attend(token).squeeze(-1) + (torch.zeros_like(negation).masked_fill(~mask, -1e4) if sees_all else visible)
        summary = (weight.softmax(-1)[..., None] * token).sum(1)
        if self.kind == "learned":
            summary = torch.cat([summary, (q[..., None] * token).sum(1), q.sum(1, keepdim=True)], -1)
        logit = self.decide(summary)
        if self.kind == "product":
            logit = (logit * (1 - 2 * q[..., None] * self.strength.sigmoid()).prod(1)).sum(-1)
        else:
            logit = logit.squeeze(-1)
            if not sees_all:
                logit = logit * (1 - 2 * q).prod(1)
        return logit, negation, q


# Target 0 bukan negasi, 1 negasi yang tidak relevan, 2 negasi yang relevan.
def gated_loss(head, data, label_weight):
    features, mask, targets, labels = data
    logit, negation, q = head(features, mask)
    word, words = (targets > 0).float(), (targets > 0) & mask
    found = F.binary_cross_entropy_with_logits(negation[mask], word[mask], pos_weight=torch.tensor(5.0, device=logit.device))
    relevant = F.binary_cross_entropy(q[words].clamp(1e-6, 1 - 1e-6), (targets[words] > 1).float()) if words.any() else 0
    return F.binary_cross_entropy_with_logits(logit, labels) + label_weight * (found + relevant)
