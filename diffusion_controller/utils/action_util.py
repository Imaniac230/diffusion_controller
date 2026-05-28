import numpy as np
from typing import Union, List


class EMA:
    def __init__(self, action_space, beta: float, horizon_steps: int) -> None:
        assert (beta <= 1.0) and (beta >= 0.0), "Beta must be between 0 and 1."
        self._beta: float = beta
        self._horizon_steps: int = horizon_steps

        self._num_envs: int = (
            action_space.shape[0] if len(action_space.shape) > 1 else 1
        )

        self._average = np.zeros(action_space.shape)
        self._steps = np.zeros(self._num_envs, dtype=np.int64)

    def set(self, beta: float) -> None:
        assert (beta <= 1.0) and (beta >= 0.0), "Beta must be between 0 and 1."
        self._beta = beta

    def reset(
        self, action: Union[np.ndarray, None] = None, indices: List[int] = []
    ) -> None:
        assert (len(indices) == 0) or (len(indices) <= self._num_envs), (
            "Number of indices exceeds the number of environments."
        )

        if len(indices) == 0:
            indices = np.arange(self._num_envs).tolist()

        self._steps[indices] = 0

        if action is not None:
            assert action.shape == self._average.shape, (
                "Given action shape does not match the configured shape."
            )
            if len(self._average.shape) > 1:
                self._average[indices] = action[indices]
            else:
                self._average = action
            return

        if len(self._average.shape) > 1:
            self._average[indices] = np.zeros_like(self._average[indices])
        else:
            self._average = np.zeros_like(self._average)

    def update(self, action: np.ndarray) -> np.ndarray:
        assert action.shape == self._average.shape, (
            "Given action shape does not match the configured shape."
        )

        self._steps += 1
        self._steps[self._steps >= self._horizon_steps] = 0
        update_indices = self._steps.nonzero()[0].tolist()
        reset_indices = np.nonzero(self._steps == 0)[0].tolist()
        assert len(update_indices) + len(reset_indices) == self._num_envs

        if len(reset_indices) != 0:
            self.reset(action, reset_indices)
        if len(update_indices) != 0:
            self._update(action, update_indices)

        return self._average

    def _update(self, action: np.ndarray, indices: List[int]):
        assert (len(indices) == 0) or (len(indices) <= self._num_envs), (
            "Number of indices exceeds the number of environments."
        )

        if len(self._average.shape) > 1:
            self._average[indices] = (self._beta * self._average[indices]) + (
                (1.0 - self._beta) * action[indices]
            )
        else:
            self._average = (self._beta * self._average) + ((1.0 - self._beta) * action)
