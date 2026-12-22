# Hypothesis notes

`hypothesis_tests.tex` and its compiled PDF hold the formal hypotheses (H1.1–H1.4, H2.1), with every figure and statistics table. The interpretation boxes are left empty.

To rebuild everything, run these from the repo root:

```bash
python docs/hypothesis_tests/scripts/make_figs.py docs/hypothesis_tests/figs      # data figures
python docs/hypothesis_tests/scripts/task_cards.py docs/hypothesis_tests/figs/task_cards.pdf
python docs/hypothesis_tests/scripts/md2tex.py <summary.md> docs/hypothesis_tests/tables/<name>.tex 2
cd docs/hypothesis_tests && latexmk -pdf hypothesis_tests.tex
```

**Schematic PNGs:** these are rendered from the SVGs. `ablation_shaped.png` is the shaped-grid version of `initialisation_prelim_test/ablation_schematic.svg`.

**Inputs:**
- the `summary.md` files under `initialisation_prelim_test/results/{grid,grid_shape20_start10-20_jax,dynamic}`;
- `experiments/results/wall_transfer/dynamic/analysis`;
- `transfer_test/results_jax/analysis`.
