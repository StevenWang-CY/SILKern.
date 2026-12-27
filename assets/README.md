# Figures

Every SVG here is drawn by a script and checked by [`tests/test_figures.py`](../tests/test_figures.py),
which draws them again and compares.

```bash
python -m pip install -e ".[dev]"
python tools/render_figures.py   # fig-fold, fig-system, fig-localize, fig-attend, fig-text, fig-cost
python tools/render_brand.py     # logo, wordmark, social card
```

| File | Shows | Data |
|---|---|---|
| `fig-fold.svg` | The method on 1, 2 and 4 ranks | Computed by the reference while drawing |
| `fig-system.svg` | What each of two ranks does for one query | Computed by the reference while drawing |
| `fig-localize.svg` | How `localize` finds and groups the slots of a rank | Computed by the reference while drawing |
| `fig-attend.svg` | How `attend` adds eight tokens of a strand | None |
| `fig-text.svg` | When generated text stops being the same as on one rank | `evidence/decode-qwen3-1.7b.json` |
| `fig-cost.svg` | Speed against gathering first | `evidence/cost-*.json` |

Each figure has a `-narrow.svg` version for phones. `cover.png` is a screenshot of `banner.svg` at
1280 × 640, for the repository's social preview.

**Style.** One message per figure. Two type sizes of STIX Two Text, with variables in its italic.
Color carries meaning: strands in the diagrams, red for digits that change, blue for SILKern, and gray
for what it is compared with. Names stand next to what they name instead of in a legend. Both GitHub
themes have their own palette.

[`tools/figure_style.py`](../tools/figure_style.py) knows where every label is, and refuses to save a
figure in which one leaves the canvas, touches another or a line, or lies beneath a shape. Look at
the result at 840 and 340 pixels in both themes before committing it.
