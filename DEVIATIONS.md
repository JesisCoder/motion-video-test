# Choices that PLAN.md did not settle

PLAN.md was committed in the private working repository on 24 December 2026. Its wording was lightly edited for this copy, but the tests and rules are the same. This file lists the choices made afterwards, where the plan was silent or could be read in more than one way. It was committed there before any final pair (seeds 200 to 229) was scored by any judge. Only the wording of this file was edited after scoring, not any choice or rule. The private repository's Git history shows the order. The history of this copy does not.

The choices were made while the code was being written, and I reviewed the main choices. The choices in the two tables were already in the code committed before scoring, except where marked. The rules for the conclusion were added later, also before scoring, with the code that applies them (`src/conclude.py`).

## Main choices

| Choice | What the plan says | What was done | Why |
| --- | --- | --- | --- |
| Number of dots in `opposite_dots` | Gives no number. My earlier project brief said "about 120". | 140 dots, 3 x 3 pixels, never overlapping, half black and half white, moving 3 pixels per frame | All videos must have contrast 0.15. With 120 dots, even pure black and white dots cannot reach it. |
| Targeting check | Average separation must be larger in the designed layer than in the other layer, in units of natural-clip spread. It does not name one measure. | Two measures must both pass: the root mean square over all 160 numbers of the layer, and the gap along the designed direction | This is the stricter reading. On debug pairs from an older recipe, the first measure alone was close for `res0` (11.8 against 10.5), so the second was added. This choice was made after those debug results were seen, but before any judge scores existed. |
| When a check "supports" the main result | For A, C and D: same sign, with a 95% interval that excludes zero. It gives no rule for B, E and F. | The same rule is used for all checks, A to F | One rule for every check leaves no room to choose later. The conclusion table still uses only A, C and D. |

### When a result fits more than one row of the conclusion table

- If an accepted judge gives a clear result in the opposite direction, the conclusion is "Inconclusive", whatever the other rows say.
- If the main test has p < 0.05 but the 90% interval is inside the limit, I report a consistent difference that is too small to matter by my limit.
- If several cautions apply, I report all of them.

## Smaller choices

| Choice | What was done |
| --- | --- |
| Central position | Row 14, column 14 (counting from 0) of the 28 x 28 layer |
| Order of steps in the centre recipe | Smooth, apply the mask, set brightness and contrast, shift, then run DorsalNet. Saved videos are not shifted. |
| Edge of the mask | Fades from 1 to 0 between radius 48 and 54 pixels |
| Random shifts | A new shift at each update, the same for both videos and for every pair |
| Difference in frame-to-frame change (check B) | Root mean square gap between the two videos' frame differences |
| Better-predicted half (check F) | Neurons above the median validation correlation |
| Unfamiliarity (check G) | Root mean square distance to the nearest training clip in the judge's normalised features. The 40 natural test clips are the reference. |
| Gate 1 for the second seed (check C) | 0.30, the same as the main judge |
| Bootstrap | 10,000 resamples of the pairs |
| A "clear" opposite result (added with the conclusion rules) | For check C or D: the opposite sign to the main mean difference, with a 95% interval that excludes zero |
| A designed kind is "above" its random kind (added with the conclusion rules) | Positive mean difference, with p < 0.05 after Holm's correction |
| Opening sentence when the main test has p < 0.05 and cautions apply (added with the conclusion rules) | "With the main judge, [kind] pairs separate predicted responses more." Every caution follows it. |

## Runs that were discarded

An earlier set of pairs (old recipe, seeds 0 to 19) was started before PLAN.md was received. It was stopped before any file was saved, because the plan replaced that recipe and those seeds. It was never scored.
