"""Map exact model text positions to the instruction and discretized state."""

import dataclasses

import numpy as np
from openpi import transforms
from openpi.models import tokenizer


@dataclasses.dataclass
class TextCapture:
    prompt: str | None = None
    state: np.ndarray | None = None
    processor: object | None = None

    def wrap(self, composite):
        """Observe the existing tokenizer's input immediately after normalization."""
        if not isinstance(composite, transforms.CompositeTransform):
            return composite

        def wrap_transform(transform):
            if isinstance(transform, transforms.CompositeTransform):
                return self.wrap(transform)
            if not isinstance(transform, transforms.TokenizePrompt) or not transform.discrete_state_input:
                return transform
            if type(transform.tokenizer) is not tokenizer.PaligemmaTokenizer:
                return transform

            def observe(data):
                prompt, state = data.get("prompt"), data.get("state")
                if prompt is not None and state is not None:
                    prompt_arr = np.asarray(prompt)
                    state_arr = np.asarray(state)
                    if prompt_arr.size == 1 and state_arr.ndim in (1, 2) and state_arr.size == state_arr.shape[-1]:
                        self.prompt = prompt_arr.item()
                        self.state = state_arr.reshape(-1).copy()
                        self.processor = transform.tokenizer._tokenizer
                return transform(data)

            return observe

        return transforms.compose(tuple(wrap_transform(transform) for transform in composite.transforms))

    def masks(self, ids, valid):
        instruction = np.zeros_like(valid, dtype=bool)
        state = np.zeros_like(valid, dtype=bool)
        unknown = instruction, state, np.bool_(False)
        if not isinstance(self.prompt, str) or self.processor is None:
            return unknown

        # This is the stock PaligemmaTokenizer format. Verify every visible model
        # ID below before relying on these character offsets, including after truncation.
        cleaned = self.prompt.strip().replace("_", " ").replace("\n", " ")
        values = np.digitize(self.state, bins=np.linspace(-1, 1, 257)[:-1]) - 1
        state_text = " ".join(map(str, values))
        instruction_start = len("Task: ")
        instruction_end = instruction_start + len(cleaned)
        state_start = instruction_end + len(", State: ")
        state_end = state_start + len(state_text)
        prompt = f"Task: {cleaned}, State: {state_text};\nAction: "
        pieces = self.processor.encode_as_immutable_proto(prompt).pieces
        count = int(valid.sum())
        visible_ids = [self.processor.bos_id(), *(piece.id for piece in pieces)][:count]
        if not np.array_equal(ids[valid], visible_ids) or not np.all(valid[:count]):
            return unknown

        visible = pieces[:max(count - 1, 0)]  # Leading BOS has no source characters.
        if any(piece.surface != prompt[piece.begin:piece.end] for piece in visible):
            return unknown

        def contained(piece, start, end):
            begin, finish = piece.begin, piece.end
            return (begin < end and finish > start and begin < finish
                    and not prompt[begin:min(finish, start)].strip()
                    and not prompt[max(begin, end):finish].strip())

        for index, piece in enumerate(visible, start=1):
            instruction[index] = contained(piece, instruction_start, instruction_end)
            state[index] = contained(piece, state_start, state_end)
        return instruction, state, np.bool_(True)
