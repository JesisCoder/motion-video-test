# Do AI-generated training videos reach the brain stage they are designed for?

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/JesisCoder/motion-video-test/blob/main/notebooks/demo.ipynb)

DorsalNet, a neural network of motion vision, has been used to design videos for training human sight [1]. Some target an early layer (`res0`), others a late layer (`res2`). I found no recordings that check whether each kind reaches the intended brain stage. Here, a separate network (the "judge"), trained on recordings from 2,244 macaque MT/MST neurons [2], predicts how differently those neurons would respond to the two videos of each pair.

**These are predicted responses, not recordings.**

| Pair designed for the early layer (`res0`) | Pair designed for the late layer (`res2`) |
| --- | --- |
| ![Two videos side by side, designed to differ in res0](figures/pair_centre_res0.gif) | ![Two videos side by side, designed to differ in res2](figures/pair_centre_res2.gif) |

## Main finding

I wanted to find out whether videos designed for a late layer of DorsalNet, a neural network of motion vision, separate the predicted responses of motion-area (MT/MST) neurons more than videos designed for an early layer.

I tested this by training a separate network, the judge, on recordings of 2,244 units from two macaques. I made 30 video pairs of each kind and measured how differently the judge's predicted neurons responded to the two videos in a pair. I fixed the analysis plan before scoring the final videos.

With the main method, I found no clear difference. Early-layer pairs scored 0.240 and late-layer pairs 0.266 (difference 0.026, 95% interval -0.009 to 0.063, p = 0.19). Under my plan's rule, the two kinds are practically equal for this judge, but only just: the 90% interval ended at 0.05705 and my limit was 0.05722. The designed direction was also not shown to beat a random direction in either layer.

When I made the videos the other way, by targeting the whole layer instead of its centre, early-layer pairs scored clearly higher: 0.443 against 0.237 (corrected p = 0.00004).

This matters because the answer changed with the way the videos were made. Knowing which layer a video targets is not enough to predict how strongly it will separate these neurons' responses.

**Result under the rules fixed before scoring: "The two kinds are practically equal for this judge." This only just holds.** The 90% interval ends at 0.0570 and the limit is 0.0572, so read it as a borderline result, not as strong evidence that the two kinds are the same.

![Separation score by kind of video, one dot per pair](figures/figure2_scores.png)

| Main test: `res2` minus `res0`, centre recipe, 30 pairs | Result |
| --- | --- |
| Mean score, `res0` pairs and `res2` pairs | 0.240 and 0.266 |
| Mean difference (95% interval) | 0.026 (-0.009 to 0.063) |
| p-value, two-sided paired sign-flip test | 0.19 |
| Practically equal? | Yes, only just: 90% interval -0.004 to 0.0570, limit ±0.0572 |

- **The recipe matters.** When whole layers were targeted instead of their centre, `res0` pairs separated the responses more: 0.443 against 0.237 (Holm p = 0.00004).
- **The chosen direction was not shown to matter.** Designed pairs did not clearly beat pairs pushed in random directions, in `res0` (Holm p = 0.32) or `res2` (Holm p = 0.13).
- **Checks.** Dividing by motion difference (B) gave a clear difference in favour of `res2` (p = 0.016). The other checks did not, and no other judge clearly pointed the opposite way.

![Main difference under each check](figures/figure3_checks.png)

## Can the judge be trusted?

| Check | Needed | Main judge | Second seed | Other design |
| --- | --- | --- | --- | --- |
| Squared correlation on 40 unseen natural clips | above 0.30 (other design: 0.25) | 0.324 | 0.326 | 0.276 |
| Score for opposite moving dots, compared with noise | at least 3 times | 4.7 | 4.0 | 8.8 |

All three judges were accepted. Chance level for the first check is about 0.026 ([Figure 1](figures/figure1_accuracy.png)).

## What was known, and what is new

- **Known:** the way of designing the videos [1], the recordings and the type of judge [2], and DorsalNet itself [3]. `res0` predicts these neurons best of four DorsalNet layers. This project replicated that (0.249, against 0.200 for `res2`).
- **New, as far as I found:** testing layer-targeted motion videos with a separate model fitted to MT/MST neurons. My search was limited.

The analysis was fixed in [PLAN.md](PLAN.md) before any final pair was scored. Choices the plan left open are in [DEVIATIONS.md](DEVIATIONS.md). This is a cleaned copy of my private working repository. The plan was committed there before scoring. Its wording was lightly edited for this copy, but the tests and rules are the same.

Earlier rough pilots were seen before the plan was fixed. The plan reports them, and their data are not used here.

## Limits

My project cannot show how real neurons respond to these videos, because the responses are predicted. New recordings are needed to test that.

- The judge is imperfect. Its mean squared correlation on 40 unseen clips was 0.324. The main-method videos were also slightly less like its training clips than natural test clips were, so its predictions may be less reliable for them.
- "Practically equal" is a fragile result. It depends on the limit I chose, and a slightly wider interval would have crossed it.
- Motion may matter. When I allowed for differences in frame-to-frame change, late-layer pairs scored higher (p = 0.016). The other five comparison checks showed no clear difference.
- I cannot say why the two methods disagree. They differ in several ways, and I did not test each one separately.
- I cannot name the brain area responsible. MT and MST are combined, and 1,781 of the 2,244 units came from one animal.
- My plan was informed by early pilots. I saw their results before fixing the plan, so I used new videos for the final test.
- This does not contradict the original training study. My videos were not the ones it used, and I did not measure learning or test any patient.

## Try it

- **In the browser:** click the Colab badge, then **Runtime > Run all**. It measures the videos again, repeats the main test on the saved scores and redraws the main figure. It needs no GPU and no dataset.
- **On your computer:** see [docs/METHODS.md](docs/METHODS.md) for the setup, every step and the file each number comes from.

**The trained judge is not shared.** It learned from video clips under the Ego4D licence, which allows research and education but no redistribution or modification of the clips. It doesn't clearly cover a model trained on them. To retrain it, accept the Ego4D licence, download STSBench, then follow [Retrain the judge](docs/METHODS.md#retrain-the-judge). In short:

```
git clone https://github.com/et22/stsbench external/stsbench
python -m src.data
python -m src.judge
```

## Next steps

- Score the preprint's own videos, if its public data include them.
- Move closer to the preprint: 2,000 updates per video, 11 frames, colour.
- Try more kinds of judge.
- Show the videos while recording from real neurons. Only this can confirm the predictions.

## Licence

My own code is under the [MIT licence](LICENSE). That licence does not cover the parts adapted from other projects, the dataset, the video clips or DorsalNet, which keep their own terms. The neuron readout, loss and training recipe are adapted from STSBench, which built on code released with the THINGS ventral stream dataset (TVSD). Details are in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

## Credits

1. Valibeigi, Pandey, Pack, Bakhtiari (2026). [Hierarchical control of visual perceptual learning with model-synthesized stimuli](https://www.biorxiv.org/content/10.64898/2026.11.23.768712v1). bioRxiv.
2. Trepka et al. (2025). [STSBench](https://github.com/et22/stsbench): recordings (CC-BY) and code (MIT). Its clips come from Ego4D.
3. Mineault, Bakhtiari, Richards, Pack (2021). [Your head is there to move you around](https://papers.nips.cc/paper/2021/file/f1676935f9304b97d59b0738289d2e22-Paper.pdf). NeurIPS. DorsalNet.
4. [THINGS ventral stream dataset (TVSD)](https://doi.gin.g-node.org/10.12751/g-node.hc7zlv/), CC BY 4.0. Its released code is the origin of the readout.
