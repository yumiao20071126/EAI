"""Single GPU smoke test. No fallback to CPU, no training data or saved models."""
import os

import torch

from learn.models import ModelConfig, Policy, count_params
from learn.common import DEFAULT_CAMERAS


def main():
    if not os.environ.get("SLURM_JOB_ID") or not torch.cuda.is_available():
        raise RuntimeError("Run through Slurm on a CUDA compute node")
    print("Slurm", os.environ["SLURM_JOB_ID"], "torch", torch.__version__, "CUDA", torch.version.cuda)
    print("card", torch.cuda.get_device_name(0), "free and total MiB",
          [n // 2**20 for n in torch.cuda.mem_get_info(0)])
    torch.manual_seed(37)
    for task in ("lift", "sort"):
        cams = DEFAULT_CAMERAS[task]
        torch.cuda.reset_peak_memory_stats()
        model = Policy(ModelConfig(cameras=cams, aux_dim=16)).cuda()
        images = torch.rand(8, len(cams), 3, 96, 128, device="cuda")
        q = torch.rand(8, 12, device="cuda")
        out = model(images, q)
        loss = out["action"].square().mean() + 0.1 * out["aux"].square().mean()
        loss.backward()
        torch.cuda.synchronize()
        if (out["action"].shape != (8, 10, 12) or not loss.isfinite()
                or not all(p.grad is not None and p.grad.isfinite().all() for p in model.parameters())):
            raise RuntimeError("Invalid gradient or output")
        print(task, "params", count_params(model), "batch 8 peak allocated MiB",
              round(torch.cuda.max_memory_allocated() / 2**20, 1))
        del model, images, q, out, loss


if __name__ == "__main__":
    main()
