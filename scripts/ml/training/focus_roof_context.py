"""Apply the pinned SAM 3 model inside fixed prompt windows in memory. All offsets stay in native pixels."""

import numpy as np
from PIL import Image

from .reserve_roof_context import WORK, digest, read, sam
from .windows_roof_context import WINDOWS

CACHE = WORK / "focused"


def main():
    import torch

    from .sam3_mac import smoke_infer as engine

    if digest(engine.WEIGHTS) != sam.WEIGHT:
        raise ValueError("Checkpoint")
    CACHE.mkdir(exist_ok=True)
    _, proc, _ = engine.load_torch_model(engine.WEIGHTS, "mps", "fp32")
    proc.confidence_threshold = 0.12
    for i, r in enumerate(read(WINDOWS)):
        target = CACHE / (r["id"] + ".npz")
        if target.exists():
            with np.load(target) as z:
                if (
                    str(z["sha"]) != r["sha"]
                    or list(z["crop"]) != r["crop"]
                    or str(z["checkpoint"]) != sam.WEIGHT
                ):
                    raise ValueError(r["id"])
            continue
        if digest(r["photo"]) != r["sha"]:
            raise ValueError("Photo drift")
        with Image.open(r["photo"]) as im:
            data = im.crop(tuple(r["crop"])).convert("RGB")
        state = proc.set_image(data)
        out = dict(crop=r["crop"], sha=r["sha"], checkpoint=sam.WEIGHT, prompts=sam.PROMPTS[:2])
        for j, prompt in enumerate(sam.PROMPTS[:2]):
            proc.reset_all_prompts(state)
            obs = proc.set_text_prompt(prompt=prompt, state=state)
            conf = obs["scores"].detach().float().cpu().numpy().ravel()
            keep = np.argsort(-conf)[:16]
            masks = obs["masks_logits"].detach().cpu().numpy()[keep, 0]
            out["p" + str(j)] = np.rint(255 * masks).astype("uint8")
            out["s" + str(j)] = conf[keep]
        with target.with_suffix(".part").open("wb") as f:
            np.savez_compressed(f, **out)
        target.with_suffix(".part").rename(target)
        del state, obs
        if i % 20 == 0:
            torch.mps.empty_cache()
            print(i + 1, r["role"])
    print("Done", i + 1)


if __name__ == "__main__":
    main()
