# Training score-band coverage

The fixed 2,048-example sample comes only from the original 5,604-example training pool.
It keeps at least `min(8, available)` examples of every band observed in each criterion.
Rare bands are covered first, then the remaining sample follows proportional half-band
mean-label strata. No essay is duplicated or synthesized. Seed: 215.

Each column counts the same 2,048 essays by that criterion. A dash means the original
training pool has no examples for that criterion/band. Bands absent from the pool, such
as 0 and 3, cannot be truthfully added by sampling.

| Band | TR | CC | LR | GRA |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 1 | 1 | — | — |
| 2 | 1 | 1 | — | — |
| 4 | 371 | 420 | 669 | 646 |
| 4.5 | 17 | — | — | — |
| 5 | 328 | 252 | 208 | 148 |
| 5.5 | 82 | 2 | — | — |
| 6 | 405 | 735 | 340 | 244 |
| 6.5 | 72 | 8 | — | — |
| 7 | 293 | 431 | 271 | 132 |
| 7.5 | 23 | 2 | — | — |
| 8 | 147 | 8 | 374 | 251 |
| 8.5 | 7 | — | — | — |
| 9 | 301 | 188 | 186 | 627 |

The complete pool/sample counts and SHA-256 values are in [the machine-readable audit](training-subset-coverage.json).
The separate validation/test files and the frozen 96 test IDs are unchanged. All selected
training examples fit the pinned tokenizer's context cap; [context audit](context-length-audit.json).
Coverage is a data property, not proof of equal prediction quality across bands or examiner calibration.
