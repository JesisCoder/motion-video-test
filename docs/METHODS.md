# How it works, and how to run it

All settings are in [config.py](../config.py). The analysis was fixed in [PLAN.md](../PLAN.md) before scoring. Choices the plan left open are in [DEVIATIONS.md](../DEVIATIONS.md).

## The pipeline

| Step | Code | Output |
| --- | --- | --- |
| 1. Load 4,493 training and 40 test clips, 5 frames each | `src/data.py` | `results/data_check.json` |
| 2. Train the judge on the recordings | `src/judge.py` | `results/judge_*.json`, `results/judge_*_neurons.csv` |
| 3. Compare DorsalNet's layers (a replication) | `src/layers.py` | `results/layers.json` |
| 4. Make the video pairs and check their targeting | `src/synth.py` | `results/synth_final.json` |
| 5. Make the control videos | `src/controls.py` | made again whenever needed |
| 6. Score the pairs, run the tests and checks A to G | `src/score.py` | `results/scores.csv`, `results/tests.json` |
| 7. Apply the conclusion rules | `src/conclude.py` | `results/conclusion.json` |
| 8. Draw the figures | `src/figures.py` | `figures/` |

**DorsalNet** designs the videos. **The judge** scores them. They are different networks: DorsalNet never sees a neuron, and the judge is trained only on recordings. If DorsalNet judged its own videos, a high score would only show that the design step worked.

**The judge.** A clip of shape (3 colours, 5 frames, 64, 64) goes through a 3D convolutional network and becomes 32 channels x 5 frames x 8 x 8 positions. Each neuron then learns *where* to look (64 weights) and *what* to look for (160 weights). Missing responses are left out of the loss.

**The score.** The judge predicts 2,244 responses to each video of a pair. Each neuron's difference is divided by its typical error on validation clips. The score is the root mean square over neurons. The video pair is the unit in every test, because all neurons are judged on the same videos.

## Where each number in the README comes from

| Number | File in `results/` | Entry |
| --- | --- | --- |
| 0.240, 0.266, 0.443, 0.237 | `tests.json` | `mean_scores`, main judge, `centre_*` and `whole_*` |
| 0.026, -0.009 to 0.063, p = 0.19 | `tests.json` | `main` |
| -0.004 to 0.0570 (0.05705), limit 0.0572 (0.05722) | `tests.json` | `main`: `interval_90`, `equality_limit` |
| Holm p = 0.00004, 0.32, 0.13 | `tests.json` | `secondary`: `p_holm` |
| 1,781 units from one animal | `tests.json` | `checks`: `E_monkey_A`, `neurons` |
| p = 0.016 (check B) | `tests.json` | `checks`: `B_motion` |
| 0.324, 0.326, 0.276 and 4.7, 4.0, 8.8 | `tests.json` | `judges`: `test_mean_r2`, `dots_over_noise` |
| Chance 0.026 | `judge_*.json` | `chance_mean_r2` |
| 0.249, 0.200 | `layers.json` | `test_mean_r2` |
| 2,244 neurons, 40 test clips | `data_check.json` | `neurons`, `test_clips` |

## Run it

Python 3.15 was used, on a CPU. A GPU is used if there is one.

```
git clone https://github.com/JesisCoder/motion-video-test
cd motion-video-test
python -m venv .venv
.venv\Scripts\activate            # Windows. On Linux or macOS: source .venv/bin/activate
pip install -r requirements.txt
python -m pytest tests
python -m src.figures             # redraw the figures from the saved results
```

## Retrain the judge

The trained judge is not shared, because the licence of the video clips doesn't clearly cover a model trained on them. To train it yourself:

1. Read and accept the [Ego4D licence](https://ego4d-data.org/docs/start-here/), which the dataset's page requires before you access the clips.
2. Download [STSBench from Kaggle](https://www.kaggle.com/datasets/ethantrepka1/stsbench/) (395 MB) and unzip it into `data/stsbench/`.
3. Get the STSBench code, which includes DorsalNet and its weights:
   ```
   git clone https://github.com/et22/stsbench external/stsbench
   ```
4. Run the steps in order. A stopped training run continues from its last finished epoch, and finished groups of videos are kept.
   ```
   python -m src.data
   python -m src.judge
   python -m src.judge --seed 43
   python -m src.judge --core Simple3DConvNet3
   python -m src.layers
   python -m src.synth
   python -m src.score
   python -m src.conclude
   python -m src.figures
   ```

Small differences in the numbers are normal on another computer or library version.

## Data and licences

| Material | Terms | In this repository? |
| --- | --- | --- |
| STSBench neural recordings | CC-BY | No. Only summaries, such as accuracy per neuron |
| STSBench video clips, from Ego4D | Research and education only. No commercial use, redistribution or modification | No |
| STSBench code, with DorsalNet | MIT for the STSBench code. Code from other projects keeps its own licence | No, it is downloaded |
| Trained judges | Not clearly covered by the clips' licence | No |
| Generated video pairs | Made by this project from random noise | Yes, in `release/` |

Adapted code and its licences are listed in [THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md).
