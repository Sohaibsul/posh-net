# Weights (sohaibsulman/posh-net, Hugging Face model repository)

https://huggingface.co/sohaibsulman/posh-net

Weights only (optimizer states removed), PyTorch `torch.load(path, map_location="cpu")` -> state dict (`*.pt`), or a folder for the aligned encoder.

Download everything: `huggingface-cli download sohaibsulman/posh-net --local-dir weights/`.

| File | What it is |
|---|---|
| `idrid/posh_s0.pt` | PoSh-Net, IDRiD official split, one seed (three seeds are averaged) |
| `idrid/posh_alt_s0.pt` | PoSh-Net, IDRiD, second training recipe (averaged with the first recipe in the reported IDRiD PoSh-Net) |
| `ddr/posh_s0.pt` | PoSh-Net, DDR, seed |
| `idrid/posh_s1.pt` | PoSh-Net, IDRiD official split, one seed (three seeds are averaged) |
| `idrid/posh_alt_s1.pt` | PoSh-Net, IDRiD, second training recipe (averaged with the first recipe in the reported IDRiD PoSh-Net) |
| `ddr/posh_s1.pt` | PoSh-Net, DDR, seed |
| `idrid/posh_s2.pt` | PoSh-Net, IDRiD official split, one seed (three seeds are averaged) |
| `idrid/posh_alt_s2.pt` | PoSh-Net, IDRiD, second training recipe (averaged with the first recipe in the reported IDRiD PoSh-Net) |
| `ddr/posh_s2.pt` | PoSh-Net, DDR, seed |
| `ddr/posh_ma_s0.pt` | PoSh-Net MA variant (averaged into the reported DDR PoSh-Net) |
| `idrid_cv/posh_f0.pt` | PoSh-Net, IDRiD 5-fold CV (also used for the external sets) |
| `idrid_cv/control_f0_s0.pt` | control (no towers), IDRiD CV |
| `idrid_cv/pbr_f0_s0.pt` | PBR-Net (point tower only), IDRiD CV |
| `idrid_cv/control_f0_s1.pt` | control (no towers), IDRiD CV |
| `idrid_cv/pbr_f0_s1.pt` | PBR-Net (point tower only), IDRiD CV |
| `idrid_cv/control_f0_s2.pt` | control (no towers), IDRiD CV |
| `idrid_cv/pbr_f0_s2.pt` | PBR-Net (point tower only), IDRiD CV |
| `idrid_cv/posh_f1.pt` | PoSh-Net, IDRiD 5-fold CV (also used for the external sets) |
| `idrid_cv/control_f1_s0.pt` | control (no towers), IDRiD CV |
| `idrid_cv/pbr_f1_s0.pt` | PBR-Net (point tower only), IDRiD CV |
| `idrid_cv/control_f1_s1.pt` | control (no towers), IDRiD CV |
| `idrid_cv/pbr_f1_s1.pt` | PBR-Net (point tower only), IDRiD CV |
| `idrid_cv/control_f1_s2.pt` | control (no towers), IDRiD CV |
| `idrid_cv/pbr_f1_s2.pt` | PBR-Net (point tower only), IDRiD CV |
| `idrid_cv/posh_f2.pt` | PoSh-Net, IDRiD 5-fold CV (also used for the external sets) |
| `idrid_cv/control_f2_s0.pt` | control (no towers), IDRiD CV |
| `idrid_cv/pbr_f2_s0.pt` | PBR-Net (point tower only), IDRiD CV |
| `idrid_cv/control_f2_s1.pt` | control (no towers), IDRiD CV |
| `idrid_cv/pbr_f2_s1.pt` | PBR-Net (point tower only), IDRiD CV |
| `idrid_cv/control_f2_s2.pt` | control (no towers), IDRiD CV |
| `idrid_cv/pbr_f2_s2.pt` | PBR-Net (point tower only), IDRiD CV |
| `idrid_cv/posh_f3.pt` | PoSh-Net, IDRiD 5-fold CV (also used for the external sets) |
| `idrid_cv/control_f3_s0.pt` | control (no towers), IDRiD CV |
| `idrid_cv/pbr_f3_s0.pt` | PBR-Net (point tower only), IDRiD CV |
| `idrid_cv/control_f3_s1.pt` | control (no towers), IDRiD CV |
| `idrid_cv/pbr_f3_s1.pt` | PBR-Net (point tower only), IDRiD CV |
| `idrid_cv/control_f3_s2.pt` | control (no towers), IDRiD CV |
| `idrid_cv/pbr_f3_s2.pt` | PBR-Net (point tower only), IDRiD CV |
| `idrid_cv/posh_f4.pt` | PoSh-Net, IDRiD 5-fold CV (also used for the external sets) |
| `idrid_cv/control_f4_s0.pt` | control (no towers), IDRiD CV |
| `idrid_cv/pbr_f4_s0.pt` | PBR-Net (point tower only), IDRiD CV |
| `idrid_cv/control_f4_s1.pt` | control (no towers), IDRiD CV |
| `idrid_cv/pbr_f4_s1.pt` | PBR-Net (point tower only), IDRiD CV |
| `idrid_cv/control_f4_s2.pt` | control (no towers), IDRiD CV |
| `idrid_cv/pbr_f4_s2.pt` | PBR-Net (point tower only), IDRiD CV |
| `reproductions/ddfu_net/ddr_main_s0.pt` | reproduced DDFU-Net (best validation loss) |
| `reproductions/ddfu_net/ddr_main_s1.pt` | reproduced DDFU-Net (best validation loss) |
| `reproductions/ddfu_net/ddr_main_s2.pt` | reproduced DDFU-Net (best validation loss) |
| `reproductions/ddfu_net/ddr_fix128_s0.pt` | reproduced DDFU-Net (best validation loss) |
| `reproductions/ddfu_net/ddr_fix128_s1.pt` | reproduced DDFU-Net (best validation loss) |
| `reproductions/ddfu_net/ddr_fix128_s2.pt` | reproduced DDFU-Net (best validation loss) |
| `reproductions/ddfu_net/ddr_dbl128_s0.pt` | reproduced DDFU-Net (best validation loss) |
| `reproductions/ddfu_net/ddr_dbl128_s1.pt` | reproduced DDFU-Net (best validation loss) |
| `reproductions/ddfu_net/ddr_dbl128_s2.pt` | reproduced DDFU-Net (best validation loss) |
| `reproductions/ddfu_net/idrid_main_s0.pt` | reproduced DDFU-Net (best validation loss) |
| `reproductions/ddfu_net/idrid_main_s1.pt` | reproduced DDFU-Net (best validation loss) |
| `reproductions/ddfu_net/idrid_main_s2.pt` | reproduced DDFU-Net (best validation loss) |
| `reproductions/ddfu_net/idrid_fix128_s0.pt` | reproduced DDFU-Net (best validation loss) |
| `reproductions/ddfu_net/idrid_fix128_s1.pt` | reproduced DDFU-Net (best validation loss) |
| `reproductions/ddfu_net/idrid_fix128_s2.pt` | reproduced DDFU-Net (best validation loss) |
| `reproductions/ddfu_net/idrid_dbl128_s0.pt` | reproduced DDFU-Net (best validation loss) |
| `reproductions/ddfu_net/idrid_dbl128_s1.pt` | reproduced DDFU-Net (best validation loss) |
| `reproductions/ddfu_net/idrid_dbl128_s2.pt` | reproduced DDFU-Net (best validation loss) |
| `reproductions/ddfu_net/idrid_rs_main_s0.pt` | reproduced DDFU-Net (best validation loss) |
| `reproductions/ddfu_net/idrid_rs_main_s1.pt` | reproduced DDFU-Net (best validation loss) |
| `reproductions/ddfu_net/idrid_rs_main_s2.pt` | reproduced DDFU-Net (best validation loss) |

## December 2026 revision
All revision weights are under `revision/` in the Hugging Face repository; see `docs/revision/HF_MANIFEST_revision.tsv` (file, training run, weights used).
