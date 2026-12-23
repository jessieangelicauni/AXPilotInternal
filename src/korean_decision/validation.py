import torch


# Memeriksa bentuk tensor dengan pemeriksaan yang tetap aktif meskipun Python dijalankan
# dalam mode optimasi.
def shape(tensor, expected, name):
    """Always-on shape assertion; works even with Python's -O flag."""
    if not isinstance(tensor, torch.Tensor) or tuple(tensor.shape) != tuple(expected):
        actual = (
            tuple(tensor.shape) if isinstance(tensor, torch.Tensor) else type(tensor)
        )
        raise ValueError(f"{name}: expected shape {tuple(expected)}, got {actual}")


# Menghentikan proses jika tensor berisi NaN atau Inf agar kesalahan numerik tidak
# menyebar.
def finite(tensor, name, enabled=True):
    if enabled and not torch.isfinite(tensor).all().item():
        raise FloatingPointError(f"{name} contains NaN or Inf")


# Memastikan input berupa tensor bilangan pecahan sebelum operasi neural dijalankan.
def floating(tensor, name, enabled=True):
    if not isinstance(tensor, torch.Tensor) or not tensor.is_floating_point():
        raise TypeError(f"{name} must be a floating-point tensor")
    finite(tensor, name, enabled)


# Memeriksa ID token dan mask agar ukuran, vocabulary, padding, dan device sesuai aturan
# encoder.
def tokens(ids, mask, config, name, allow_empty=False):
    if not isinstance(ids, torch.Tensor) or ids.dtype != torch.long or ids.ndim != 2:
        raise TypeError(f"{name} IDs must be a rank-2 torch.long tensor")
    if ids.shape[0] == 0 or not 1 <= ids.shape[1] <= config.max_length:
        raise ValueError(f"{name}: empty batch or length outside [1, max_length]")
    if not isinstance(mask, torch.Tensor) or mask.dtype != torch.bool:
        raise TypeError(f"{name} mask must be bool")
    shape(mask, ids.shape, f"{name} mask")
    if ids.device != mask.device:
        raise ValueError(f"{name} IDs and mask must share a device")
    if ((ids < 0) | (ids >= config.vocab_size)).any().item():
        raise ValueError(f"{name}: token ID outside vocabulary")
    if (mask & ids.eq(config.pad_token_id)).any().item():
        raise ValueError(f"{name}: padding token cannot be marked valid")
    if not allow_empty and not mask.any(dim=1).all().item():
        raise ValueError(f"{name}: every row needs a valid token")


# Mengubah skor menjadi probabilitas sambil memberi nilai nol pada posisi yang dimask
# dan menolak baris kosong.
def masked_softmax(logits, mask, dim=-1):
    """FP32 normalization; exact zeros for masked entries; rejects empty slices."""
    floating(logits, "softmax logits")
    if (
        not isinstance(mask, torch.Tensor)
        or mask.dtype != torch.bool
        or mask.device != logits.device
    ):
        raise TypeError("softmax mask must be bool on the logits device")
    try:
        expanded = torch.broadcast_to(mask, logits.shape)
    except RuntimeError as error:
        raise ValueError("softmax mask is not broadcastable") from error
    if not expanded.any(dim=dim).all().item():
        raise ValueError("softmax cannot normalize an empty slice")
    values = logits.float().masked_fill(~expanded, torch.finfo(torch.float32).min)
    result = torch.softmax(values, dim=dim).masked_fill(~expanded, 0)
    finite(result, "softmax result")
    return result
