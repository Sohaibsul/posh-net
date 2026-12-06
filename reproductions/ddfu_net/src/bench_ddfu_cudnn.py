"""Speed check only (no training, no results): DDFU-Net train step (batch 2, 512, bf16, channels_last, Adam) with
torch.backends.cudnn.benchmark off vs on. Usage: bench_ddfu_cudnn.py 0|1  -> prints ms per step."""
import os, sys, time
import torch, torch.nn.functional as F
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ddfu_model import DDFUNet  # noqa: E402
torch.backends.cudnn.benchmark = bool(int(sys.argv[1])); torch.manual_seed(0)
m = DDFUNet().cuda().to(memory_format=torch.channels_last); opt = torch.optim.Adam(m.parameters(), lr=1e-4)
x = torch.rand(2, 3, 512, 512, device='cuda').contiguous(memory_format=torch.channels_last); y = torch.randint(0, 5, (2, 512, 512), device='cuda')


def step():
    with torch.autocast('cuda', dtype=torch.bfloat16):
        lo = m(x)
    loss = F.cross_entropy(lo.float(), y); opt.zero_grad(set_to_none=True); loss.backward(); opt.step()


for _ in range(8): step()
torch.cuda.synchronize(); t = time.time()
for _ in range(40): step()
torch.cuda.synchronize(); print(f'BENCH cudnn.benchmark={sys.argv[1]} {1000 * (time.time() - t) / 40:.1f} ms/step '
                                f'mem {torch.cuda.max_memory_allocated() / 2**30:.1f}G', flush=True)
