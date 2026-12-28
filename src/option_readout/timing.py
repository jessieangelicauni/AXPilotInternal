"""Measures how long a model needs to answer."""
import logging
import time

import numpy as np
import torch

from option_readout.prompts import Prompt

NUMBER_OF_MEASUREMENTS = 100
WARM_UP_ROUNDS = 10  # The first rounds are slower and are not counted.


def make_random_prompt(number_of_tokens, option_ends):
    tokens = torch.randint(1000, 20000, (number_of_tokens,)).tolist()
    return Prompt(tokens=tokens, option_ends=option_ends)


class StopIfSlow(logging.Handler):
    """Stops the measurement when the library reports that it uses slow programs after all."""

    def emit(self, record):
        if "falling back to its reference" in record.getMessage():
            raise RuntimeError(record.getMessage())


def use_fast_programs(model):
    """Qwen3.5 has fast programs for the graphics card. They must be switched on after loading."""
    logging.getLogger("transformers.integrations.hub_kernels").addHandler(StopIfSlow())
    model.set_use_kernels(True)


@torch.inference_mode()
def measure_in_turns(model, readouts_and_prompts):
    """Times several readouts in turns, so that a warm or slow computer is equally unfair to all of them.

    `readouts_and_prompts` gives for each name a readout and its prompts.
    Returns the median and the 95th percentile in milliseconds.
    """
    times = {name: [] for name in readouts_and_prompts}
    for round_number in range(WARM_UP_ROUNDS + NUMBER_OF_MEASUREMENTS):
        for name, (readout, prompts) in readouts_and_prompts.items():
            if model.device.type == "cuda":
                torch.cuda.synchronize()
            start = time.perf_counter()
            readout.score_options(model, prompts)[0].cpu()
            if round_number >= WARM_UP_ROUNDS:
                times[name].append(1000 * (time.perf_counter() - start))
    return {name: {"median_ms": round(float(np.median(values)), 2), "p95_ms": round(float(np.percentile(values, 95)), 2)}
            for name, values in times.items()}
