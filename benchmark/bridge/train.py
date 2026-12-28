"""CPU-only residual prediction. One small final file, no optimizer snapshots."""

import sys
from pathlib import Path
import numpy as np
import torch
from torch import nn

torch.set_num_threads(1)
torch.set_num_interop_threads(1)
torch.manual_seed(521)
print(torch.__version__, np.__version__)


def load(ob):
    z = np.load(root / ("PHerc" + ob + "-train.npz"))
    return torch.from_numpy(z["x"]), torch.from_numpy(z["y"])


def train(objects, path, steps):
    x, y = [torch.cat(a, 0) for a in zip(*(load(o) for o in objects))]
    net = nn.Sequential(
        nn.Conv2d(x.shape[1], 32, 1),
        nn.SiLU(),
        nn.Conv2d(32, 32, 3, padding=1),
        nn.SiLU(),
        nn.Dropout2d(0.07),
        nn.Conv2d(32, 32, 3, padding=1),
        nn.SiLU(),
        nn.Conv2d(32, 1, 1),
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.0025)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.0001)
    val = load("0306B") if len(objects) == 1 else None
    for step in range(steps):
        i = torch.randint(len(y), (16,))
        a, b = x[i], y[i]
        pred = net(a)[:, 0]
        err = pred[:, :, 2:-2] - b[:, :, 2:-2]
        loss = ((err**2 + 1).sqrt()).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        schedule.step()
        if (step + 1) % 100 == 0:
            net.eval()
            with torch.no_grad():
                line = [step + 1, round(float(loss), 4)]
                if val:
                    d = (net(val[0])[:, 0] - val[1])[:, :, 2:-2].abs()
                    line += [
                        round(float((d < 3).float().mean()), 4),
                        round(float((d > 10).float().mean()), 4),
                    ]
                print(*line, flush=True)
            net.train()
    with path.open("xb") as f:
        np.savez(f, **{k: v.detach().numpy() for k, v in net.state_dict().items()})


if __name__ == "__main__":
    root = Path(sys.argv[1])
    train(["0175A", "0306B"], Path(sys.argv[2]), 1070)
