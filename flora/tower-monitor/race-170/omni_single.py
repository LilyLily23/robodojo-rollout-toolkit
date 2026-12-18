"""OmniJev v1.1 single-option noul path using the same model, prompt and panel pixels."""

from __future__ import annotations

from time import perf_counter_ns

from PIL import Image, ImageDraw

from backends import RISK_QUESTION, TASK, context, elapsed_ms


def compose_rgb(images, grid):
    # Match mso/panels.py from the Apache-2.0 OmniJev v1.1 release for RGB inputs <= 320 px.
    if len(images) == 1:
        return images[0]
    if any(image.mode != "RGB" or max(image.size) > 320 for image in images):
        raise ValueError("Expected RGB head-camera frames with max edge 320")
    cols, rows = grid(len(images))
    width = max(image.width for image in images)
    height = max(image.height for image in images)
    border, label = 6, 22
    canvas = Image.new("RGB", (cols * width + (cols + 1) * border,
                               rows * (height + label) + (rows + 1) * border), (32, 32, 32))
    draw = ImageDraw.Draw(canvas)
    for i, image in enumerate(images):
        row, col = divmod(i, cols)
        x = border + col * (width + border)
        y = border + row * (height + label + border)
        draw.text((x + 2, y + 4), str(i + 1), fill=(255, 255, 255))
        canvas.paste(image, (x + (width - image.width) // 2, y + label + (height - image.height) // 2))
    return canvas


class SingleNoul:
    def __init__(self, upstream):
        import torch
        from mso import panels, records

        self.torch = torch
        self.model = upstream.model
        self.grid = panels._grid
        self.markers = records.OPT_OPEN + records.OPT_CLOSE
        self.prompts = {}

    def score(self, window):
        question = {"type": "noul", "instructions": f"Task: {TASK} {context(window)} {RISK_QUESTION}"}
        start = perf_counter_ns()
        images = [image for observation in window.observations for image in observation.images]
        panel = compose_rgb(images, self.grid)
        panel_ms = elapsed_ms(start)
        start = perf_counter_ns()
        instructions = question["instructions"]
        if instructions not in self.prompts:
            content = [{"type": "image"}, {"type": "text", "text": instructions}]
            self.prompts[instructions] = self.model.proc.apply_chat_template(
                [{"role": "user", "content": content}], tokenize=False, add_generation_prompt=True,
            ) + self.markers
        encoded = self.model.proc(text=[self.prompts[instructions]], images=[panel], return_tensors="pt")
        ids = encoded["input_ids"][0].tolist()
        opens, closes = self.model._spans_of(ids)
        if len(opens) != 1 or len(closes) != 1 or closes[0] != len(ids) - 1:
            raise RuntimeError("Expected one empty noul option ending the sequence")
        encoded = {k: value.to(self.model.dev) for k, value in encoded.items()}
        processor_ms = elapsed_ms(start)
        start = perf_counter_ns()
        with self.torch.inference_mode():
            positions = self.model.model.rope_positions(encoded, None, False)
            # A single option has no sibling to isolate. Reuse the upstream
            # backbone and trained decision head in one causal forward pass.
            result = self.model.model.backbone(
                **encoded, position_ids=positions, use_cache=False, output_hidden_states=True, logits_to_keep=1,
            )
            mu = self.model._score("noul", result.hidden_states[-1][0], encoded["input_ids"][0], opens, closes, 1)
            answer = self.model._finish(question, ["yes"], [{"text": ""}], mu, 0.0)
        return float(answer["noul"]), {
            "panel_and_cleanup_ms": panel_ms,
            "processor_ms": processor_ms,
            "forward_and_readout_ms": elapsed_ms(start),
            "input_tokens": len(ids),
        }
