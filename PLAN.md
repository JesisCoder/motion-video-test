# Analysis plan: do videos designed for a late network layer separate motion-area neurons more than early-layer videos?

This plan was committed in the private working repository on 24 December 2026, before any final video pair (seeds 200 to 229) was scored. Its wording was lightly edited for this copy, but the tests and rules are the same.

## 1. Why this study

Valibeigi and colleagues used DorsalNet, a neural network of motion vision, to design video pairs for training human sight [1]. One category targets an early layer (`res0`) and the other a late layer (`res2`). In 19 people, only late-layer training clearly improved sensitivity. The authors say the brain stage each category reaches is inferred from the network, and that recordings from primates are needed to confirm it.

Four findings shape this plan:

| Finding | What it means here |
| --- | --- |
| Videos designed with one network often don't carry over to other networks or to people. This was shown for "metamers", stimuli that a network treats as the same as a natural one [2]. | DorsalNet cannot judge its own videos. A separate network must. |
| A model that explained 89% of the explainable response in area V4 for natural images explained 54% for synthetic ones [3]. In area IT, models kept as little as 20% of their usual accuracy on unfamiliar images [4]. | The judge must pass a check on artificial motion, and I must report how unfamiliar each video is to it. |
| DorsalNet's first three layers (`s1`, `res0`, `res1`) best matched V1, MT and MST, in that order [5]. The preprint calls `res0` "V1-like" in one place and matches it to MT in another [1]. | I describe videos by network layer, never as "V1 videos" or "MST videos". |
| Among DorsalNet's layers, `res0` predicts the MT/MST neurons used here best (0.289), and `res2` less well (0.250) [6]. | There is a real reason to expect either answer, so the test is two-sided. |

I found no published test of layer-targeted motion videos against a model fitted to neurons. My search was limited, so I will say "I found none", not "this is the first".

## 2. Question and competing predictions

**Main question:** when videos are made with a recipe close to the preprint's, do `res2` pairs separate the predicted responses of MT/MST neurons more, or less, than `res0` pairs?

**Second question:** does the answer depend on the recipe used to make the videos?

Possible answers to the main question:

- **Late-layer account:** `res2` pairs separate them more, because late targeting reaches later motion areas.
- **Best-match account:** `res0` pairs separate them more, because `res0` is the closest match to these neurons.
- **Low-level account:** any difference comes from simple properties, such as how different the two videos are in pixels. The checks in section 7 test this.

## 3. Data

STSBench [6]: 2,244 single and multi-units from two macaques, recorded mainly in MT and MST. The clips last 200 ms (5 frames). I use the authors' split of 4,493 training clips and 40 test clips, with 10% of the training clips held out for validation. No neuron is removed after this plan is committed.

## 4. Videos

All videos have 5 frames of 112 × 112 greyscale pixels, with mean brightness 0.482 and contrast 0.15. DorsalNet is frozen. The two videos of a pair start from almost the same noise and are pushed apart in the target layer.

**Two recipes**

| | Centre recipe (main) | Whole-layer recipe (second question) |
| --- | --- | --- |
| Part of the layer used | Its central position only | Average over all positions |
| Activity used | Each channel at each frame (32 × 5 = 160 numbers) | Each channel averaged over frames (32 numbers) |
| Direction | Second principal component from 300 natural clips | The same |
| During optimisation | Smoothing (sigma 1.7 pixels), soft circular mask (radius 54 pixels), random shifts up to 3 pixels, Adam at 0.05 | None of these, Adam at 0.02 |

The centre recipe follows the preprint more closely, so it carries the main test.

**Kinds of video, 30 pairs each**

| Kind | Purpose |
| --- | --- |
| Centre recipe: `res0`, `res2` | The main comparison |
| Centre recipe: `res0_random`, `res2_random` (a random direction for each pair) | Does the chosen direction matter? |
| Whole-layer recipe: `res0`, `res2` | Does the recipe change the answer? |
| `opposite_dots`: dots move left in one video and right in the other | Can the judge see motion? |
| `noise`: two unrelated noise videos | Baseline |

Every optimised pair gets 300 updates. Pair number i starts from the same noise in all the optimised kinds. The final seeds are 200 to 229, and debugging uses 100 to 104 only. A pair is never removed or remade because of its score.

**Targeting check, before any scoring.** In the centre recipe, the average separation of designed pairs must be larger in their own layer than in the other layer. It is measured in units of the spread across natural clips. If this fails, the videos are not layer-targeted, and I stop and report that.

**How the centre recipe still differs from the preprint.** The preprint fully optimised one pair per category, using colour video, 11 frames, 2,000 updates and extra penalties. It took its direction from DorsalNet's own training videos. I use 30 pairs from different starting noise, because one pair cannot show whether a result holds in general. My result is about videos made in this way, not about the preprint's own videos.

## 5. The judge

The judge is `Simple3DConvNet5`, trained on the recordings. I use it only if it passes both gates:

1. **Natural clips:** squared correlation on the 40 test clips, averaged over neurons, above 0.30. The authors report 0.338.
2. **Artificial motion:** mean score for `opposite_dots` at least 3 times the mean for `noise`.

If it fails, I stop and report that. The gates do not change.

## 6. Score and main test

**Score.** The judge predicts every neuron's response to both videos. Each neuron's difference is divided by its typical error on the validation clips. The separation score is the root mean square over all neurons.

**Main test.** The score of `res2` minus the score of `res0`, in the centre recipe, pair by pair, over 30 pairs. I use a two-sided paired sign-flip test with 100,000 random flips and a threshold of p < 0.05. I also report the mean difference with a 95% bootstrap interval. The unit is the video pair, not the neuron, because all neurons are judged on the same videos.

**What counts as a small difference.** I set the limit at 10% of the judge's working range, which is the mean score for `opposite_dots` minus the mean for `noise`. If the 90% interval for the difference lies wholly inside plus or minus this limit, I call the two kinds practically equal [7]. A p-value above 0.05 alone will not be reported as "no effect".

**Is 30 pairs enough?** In a small pilot of the centre recipe, the paired differences had a standard deviation of 0.096, and the limit was about 0.054. By simulation, 30 pairs then detect a difference of that size about 85% of the time, against 66% with 20 pairs. If the true difference were zero, 30 pairs would show practical equality about 84% of the time.

**Secondary tests.** These use the same sign-flip test, with Holm's correction across all four:

1. Whole-layer recipe: `res2` minus `res0`.
2. Recipe effect: the `res2` minus `res0` difference in the centre recipe, minus the same difference in the whole-layer recipe.
3. Centre recipe: `res0` minus `res0_random`.
4. Centre recipe: `res2` minus `res2_random`.

## 7. Checks on the main result

All checks repeat the main comparison in the centre recipe. They do not replace the main test. They decide how strongly I may word it.

| Check | Problem it addresses |
| --- | --- |
| **A. Score divided by pixel difference** | The two videos in one kind may simply differ more |
| **B. Score divided by difference in frame-to-frame change** | One kind may simply contain more motion |
| **C. Same judge, second random seed** | The result may depend on one training run |
| **D. Different judge, `Simple3DConvNet3`** | The result may depend on one network design |
| **E. Each monkey separately** | One animal has 1,781 of the 2,244 neurons |
| **F. Better-predicted half of the neurons**, chosen on validation clips | Poorly predicted neurons may add noise |
| **G. Unfamiliarity:** distance from each video to its nearest training clip in the judge's own features | The judge may be guessing on strange inputs |

For D, gate 1 is 0.25, because the authors report only 0.276 for this smaller network. Gate 2 is unchanged. Any rejected judge is reported.

For G, I compare the kinds and report whether unfamiliarity goes with the score. It is descriptive, with no pass or fail.

## 8. How I will word the conclusion

| Result | Conclusion |
| --- | --- |
| Main test p < 0.05, and checks A, C and D have the same sign with 95% intervals that exclude zero | "In models fitted to MT/MST neurons, [kind] pairs separate predicted responses more, and this held across judges and after allowing for pixel difference." |
| Main test p < 0.05, but A is not supported | "The difference may come from how physically different the videos are." |
| Main test p < 0.05, but C or D is not supported, or D is rejected | "The difference was found with one judge and was not confirmed by another." |
| An accepted judge gives a clear result in the opposite direction | "Inconclusive." |
| 90% interval inside the limit | "The two kinds are practically equal for this judge." |
| None of these | "The data do not settle the question." |
| Test 2 is significant | Add: "The answer depends on how the videos are made." This is a finding, not a failure. |
| A designed kind is not above its random kind | Add: "The chosen direction was not shown to matter in this layer." |

A result for `res0` does not contradict the preprint's training results. Better learning does not require larger response differences in MT/MST.

## 9. What was known before this plan

Pilots were run with separate code, and I saw the results before fixing this plan.

| Pilot | `res0` | `res2` |
| --- | --- | --- |
| Whole-layer recipe, main judge (10 pairs, 100 updates) | 0.45 | 0.18 |
| Whole-layer recipe, partly trained second judge | 0.29 | 0.12 |
| Centre recipe, main judge (6 pairs, 60 updates) | 0.25 | 0.26 |
| Centre recipe, partly trained second judge | 0.15 | 0.21 |

The whole-layer recipe favoured `res0`. The centre recipe showed no clear difference with the main judge, and it leaned towards `res2` with the second. This is why the recipe is part of the plan. The centre pilot was small and used few updates, so it does not settle anything.

The recipes, the number of pairs and the limits were chosen with these pilots in view. The final videos use new seeds, and no pilot score is included in my results.

## 10. What this study cannot show

- It uses predicted responses. Only new recordings can show what neurons do.
- MT and MST are pooled, and there is no V1. I cannot say which area drives a result.
- The judge sees 64 × 64 pixels, so fine detail is lost. This could affect the two kinds differently.
- The videos cover about 15° of view, taking the dataset's scale of about 10 pixels per degree. The preprint showed its videos at 5°.
- It cannot show that any video improves sight or helps a patient.

## 11. Extra work outside this plan

Anything not listed above is exploratory and will be labelled so. The first candidate is to score the preprint's own videos, if its public data file contains them.

## 12. Changes after commit

| Date | Change | Reason | Made before or after seeing scores? |
| --- | --- | --- | --- |
| 24 December 2026 | Wording of the introduction and of section 9 lightly edited. No test or rule changed. | Prepared for this copy of the project | After |

## References

1. Valibeigi, Pandey, Pack, Bakhtiari (2026). [Hierarchical control of visual perceptual learning with model-synthesized stimuli](https://www.biorxiv.org/content/10.64898/2026.11.23.768712v1). bioRxiv.
2. Feather et al. (2023). [Model metamers reveal divergent invariances between biological and artificial neural networks](https://pmc.ncbi.nlm.nih.gov/articles/PMC10620097). Nature Neuroscience.
3. Bashivan, Kar, DiCarlo (2019). [Neural population control via deep image synthesis](https://www.biorxiv.org/content/10.1101/461525v1). Science; preprint linked.
4. Madan et al. (2024). [Benchmarking out-of-distribution generalization capabilities of DNN-based encoding models for the ventral visual cortex](https://www.arxiv.org/pdf/2406.16935). arXiv.
5. Mineault, Bakhtiari, Richards, Pack (2021). [Your head is there to move you around](https://papers.nips.cc/paper/2021/file/f1676935f9304b97d59b0738289d2e22-Paper.pdf). NeurIPS.
6. Trepka et al. (2025). [STSBench](https://arxiv.org/html/2607.15631). NeurIPS Datasets and Benchmarks.
7. Lakens (2017). [Equivalence tests: a practical primer](https://pmc.ncbi.nlm.nih.gov/articles/PMC5502906/).
