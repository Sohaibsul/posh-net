"""Evaluate v7 Stage B checkpoints with the unchanged v6 evaluator (stage_b/code/eval_seg_v6.py: native-resolution scoring,
overlapping Gaussian tiles, flips, pooled AUPR / IoU / Dice and the npz histograms used by metrics_b.py and paired_seg.py).
ma_model.install() lets the v6 model builder construct the v7 architectures; all arguments are passed through, e.g.
  eval_ma.py --checkpoints .../ma_hbt_s0/best.pt --split test --out .../results/ma_hbt_s0_ddr_test"""
import os, runpy, sys
HERE = os.path.dirname(os.path.abspath(__file__)); V6B = '/mnt/cuanet/folder2/disk2/CUA-Net-v6_2026/stage_b/code'
sys.path.insert(0, HERE); sys.path.insert(0, V6B)
from ma_model import install  # noqa: E402
install()
sys.argv = [os.path.join(V6B, 'eval_seg_v6.py')] + sys.argv[1:]
runpy.run_path(sys.argv[0], run_name='__main__')
