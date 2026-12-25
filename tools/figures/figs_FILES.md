# Files in `paper/figs/`

| File | What it does (from its header) |
|---|---|
| `make_arch2.py` | Paper architecture figures, v2 design (2026-10-28): card layout, pseudo-3D network blocks, real best-case examples with colour lesion overlays (assets2.npz from make_assets2.py). Writes fig_paper1_arch.{pdf,png} and fig_paper2_arch.{pdf,png} (300 dpi). |
| `make_posh_arch.py` | PoSh-Net architecture figure (2026-12-01), same visual language as v7 make_arch2.py (cards, pseudo-3D slabs, real examples). Example: IDRiD_59 (official test image), PoSh-Net official-split 3-seed ensemble (saoff_s0-2, latest.pt); assets from posh_arch_assets.npz. Display thresholds 0.5 (illustration only). Writes fig_posh_arch.{pdf,png}. |
| `make_posh_boxes.py` | Qualitative box figure (DDFU-style) for Paper 2, 1 Dec 2026. IDRiD_59 (official test), PoSh-Net 3-seed ensemble (saoff_s0-2), probabilities p = 0.5 seg + 0.5 render, display threshold 0.5. One column per lesion: ground-truth components (green boxes) and predicted components (blue boxes); top: whole image, bottom: zoom on the window with most annotated pixels of that lesion. |
