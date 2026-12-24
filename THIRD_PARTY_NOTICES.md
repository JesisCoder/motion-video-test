# Third-party notices

The MIT licence in [LICENSE](LICENSE) covers only this project's own code. The parts below come from, or were adapted from, other people's work and keep their own terms.

## Adapted code in this repository

### STSBench (MIT)

Source: https://github.com/et22/stsbench

| File | Adapted parts | Changes |
| --- | --- | --- |
| `src/judge.py` | `Judge` (the neuron readout and its starting values), `recorded_error`, `smoothness_penalty` and the training recipe | Rewritten in a shorter form, with one class for all judges, checkpoints after every epoch and correlations that skip missing responses |
| `src/layers.py` | `load_dorsalnet` | Freezes the network and sets it to eval mode |
| `src/data.py` | Clip preparation: crop, number of frames and type of resizing | Clips are resized to 112 x 112 and cached |

STSBench's licence:

```
Copyright (c) 2025 Ethan Trepka

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the "Software"), to deal in the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
```

### THINGS ventral stream dataset, TVSD (CC BY 4.0)

STSBench states that its readout and training code was adapted from code released with this dataset, so the adapted parts of `src/judge.py` also descend from it.

- Source: https://doi.gin.g-node.org/10.12751/g-node.hc7zlv/
- Paper: https://www.cell.com/neuron/fulltext/S0896-6273(24)00881-X
- Licence: [Creative Commons Attribution 4.0](https://creativecommons.org/licenses/by/4.0/)
- Changes: adapted by STSBench for videos, then rewritten here as described above.

## Used, but not included here

These are downloaded separately and are not covered by this project's licence.

| Material | Source | Terms |
| --- | --- | --- |
| Judge core networks (`Simple3DConvNet5`, `Simple3DConvNet3`) | [STSBench](https://github.com/et22/stsbench) | MIT |
| DorsalNet code and weights | [Your head is there to move you around](https://github.com/patrickmineault/your-head-is-there-to-move-you-around), through STSBench | MIT. Its `resblocks.py` is adapted from Facebook's [SlowFast](https://github.com/facebookresearch/SlowFast), under an Apache licence |
| Neural recordings | [STSBench dataset](https://www.kaggle.com/datasets/ethantrepka1/stsbench/) | CC-BY |
| Video clips | [Ego4D](https://ego4d-data.org/docs/start-here/), through the STSBench dataset | Research and education only. No commercial use, redistribution or modification |
