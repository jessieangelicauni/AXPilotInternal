from dataclasses import dataclass
import math


@dataclass(frozen=True)
class ModelConfig:
    vocab_size: int = 151936
    hidden_size: int = 1024
    num_layers: int = 28
    num_heads: int = 16
    intermediate_size: int = 3072
    max_length: int = 512
    num_features: int = 1
    pad_token_id: int = 151643
    dropout: float = 0.0
    temperature: float = 1.0
    check_finite: bool = True

    # Memeriksa pengaturan model sejak awal agar ukuran layer, dropout, dan temperature
    # tidak berisi nilai yang salah.
    def __post_init__(self):
        for name in (
            "vocab_size",
            "hidden_size",
            "num_layers",
            "num_heads",
            "intermediate_size",
            "max_length",
            "num_features",
        ):
            value = getattr(self, name)
            if type(value) is not int or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if self.hidden_size % self.num_heads:
            raise ValueError("hidden_size must be divisible by num_heads")
        if (
            type(self.pad_token_id) is not int
            or not 0 <= self.pad_token_id < self.vocab_size
        ):
            raise ValueError("pad_token_id outside vocabulary")
        for name in ("dropout", "temperature"):
            value = getattr(self, name)
            if (
                isinstance(value, bool)
                or not isinstance(value, (float, int))
                or not math.isfinite(value)
            ):
                raise ValueError(f"{name} must be a finite number")
        if not 0 <= self.dropout < 1:
            raise ValueError("dropout must be in [0, 1)")
        if self.temperature <= 0:
            raise ValueError("temperature must be positive")
        if type(self.check_finite) is not bool:
            raise ValueError("check_finite must be bool")
