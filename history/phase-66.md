[All phases](README.md) · Milestone 7 · Phase 66

# Which matters more, selection or editing?

Each row pairs one controller’s top 200 requests with another controller’s recorded edits on those same requests. The comparison uses all 400 available outcomes for each editor, so there is no guesswork about a skipped edit. Switching from G’s selection to H’s raised G’s success count from 23.3 to 25.7 per 100. With H selecting, the two editors tied on strict success to one decimal. These swaps are descriptive.

A and B reconstruct the two combined heads from Milestone 6 using its training recipe. G and H add outcome modeling and revision. A and G adapt the pretrained d1-Omni-600M head. B and H train a matched head from random initialization. All four use the same pretrained request representations. C is a fixed layer-zero rule.

*Historical record. Labels and evaluation panels can change between milestones.*

| Selector | Editor | Strict / 100 | Harmful / 100 | Lost / 100 |
| --- | ---: | ---: | ---: | ---: |
| A | A | 26.7 | 31.0 | 55.3 |
| A | B | 25.0 | 26.5 | 43.7 |
| B | A | 24.5 | 28.2 | 50.8 |
| B | B | 22.8 | 29.0 | 51.0 |
| G | G | 23.3 | 26.0 | 48.7 |
| G | H | 23.0 | 20.3 | 33.5 |
| H | G | 25.7 | 25.8 | 46.2 |
| H | H | 25.7 | 24.0 | 44.0 |

![Phase 66 · Which matters more, selection or editing? · 1](figures/66-1.png)

Source: master notebook, cells 281–282 (one-based). [Date provenance](README.md#dates).
