# Files in `paper/`

| File | What it does (from its header) |
|---|---|
| `build_main.py` | Builds main.tex of Paper 2 in the Springer Nature (sn-jnl) format used by DDFU-Net (Annals of Biomedical Engineering): unnumbered sections Introduction / Materials / Methods / Results / Discussion / Conclusions, back matter with Declarations. Table bodies of the published-comparison tables are taken unchanged from ../p2/main.tex (Elsevier version, 1 Dec 2026); underline (second best) -> italic, as |
| `gen_ddfu_tables.py` | Paper 2 (Springer Nature version): DDFU-Net reimplementation tables, generated from the result files (PoSh-Net values copied from P2E18.md / P2E19.md and the paper table; DDFU values read from json). Sources: results/ddfu/P2E20_*_s012*.json (DDFU reimplementation, 3-seed ensembles; hnat = native, h512 = 512x512 protocol), results/ddfu/P2E20_boot_*.json (paired image bootstrap, PoSh-Net minus DDFU) |
