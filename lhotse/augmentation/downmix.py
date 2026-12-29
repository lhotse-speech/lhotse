from dataclasses import dataclass
from typing import Optional

import numpy as np

from lhotse.augmentation.transform import AudioTransform
from lhotse.utils import Seconds


@dataclass
class Downmix(AudioTransform):
    """Average all input channels to mono before mixing recordings."""

    def __call__(self, samples: np.ndarray, sampling_rate: int) -> np.ndarray:
        return samples.mean(axis=0, keepdims=True)

    def reverse_timestamps(
        self, offset: Seconds, duration: Optional[Seconds], sampling_rate: int
    ) -> tuple[Seconds, Optional[Seconds]]:
        return offset, duration
