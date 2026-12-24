"""All settings in one place."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent

# Folders
DATA_DIR = ROOT / "data"
STSBENCH_DATA = DATA_DIR / "stsbench"
CLIP_DIR = STSBENCH_DATA / "dorsal_stream" / "dorsal_stream"
DATASET_FILE = STSBENCH_DATA / "dorsal_stream_dataset.pickle"
NEURON_TABLE_FILE = STSBENCH_DATA / "dorsal_stream_neuron_table.pickle"
CACHE_DIR = DATA_DIR / "cache"
PREVIEW_DIR = DATA_DIR / "previews"  # shows dataset clips, so it is never committed
STSBENCH_CODE = ROOT / "external" / "stsbench" / "encoding"
RESULTS_DIR = ROOT / "results"
FIGURES_DIR = ROOT / "figures"
CHECKPOINT_DIR = ROOT / "checkpoints"

# Clips: 5 frames, cropped to a 150 x 150 square, then resized
N_FRAMES = 5
CROP_TOP, CROP_BOTTOM = 115, 265
CROP_LEFT, CROP_RIGHT = 260, 410
CLIP_SIZE = 112

# What the dataset must contain
N_TRAIN_CLIPS = 4493
N_TEST_CLIPS = 40
N_NEURONS = 2244

SEED = 42

# Judge
JUDGE_SIZE = 64
JUDGE_MEAN = (0.485, 0.456, 0.406)
JUDGE_STD = (0.229, 0.224, 0.225)
VAL_FRACTION = 0.1
EPOCHS = 15
BATCH_SIZE = 32
LEARNING_RATE = 1e-3
LR_DROP_EPOCH = 10
LR_DROP_FACTOR = 0.1
WEIGHT_DECAY = 1e-5
SMOOTH_WEIGHT = 1e-5
JUDGE_MIN_R2 = 0.30

# DorsalNet
DORSALNET_WEIGHTS = STSBENCH_CODE / "baselines" / "dorsalnet" / "checkpoints" / "dorsalnet.pt"
DORSALNET_MEAN, DORSALNET_STD = 0.482, 0.294
LAYERS = ("s1", "res0", "res1", "res2")
POOL_SIZE = 7
RIDGE_PENALTIES = tuple(10.0 ** power for power in range(0, 8))

# Video pairs (see PLAN.md, section 4)
N_NATURAL = 300
BRIGHTNESS, CONTRAST = 0.482, 0.15
START_DIFFERENCE = 0.01
UPDATES = 300
PIXEL_LEARNING_RATE = {"centre": 0.05, "whole": 0.02}
SMOOTH_SIGMA = 1.7
MASK_RADIUS, MASK_EDGE = 54, 6
MAX_SHIFT = 3
KINDS = ("centre_res0", "centre_res2", "centre_res0_random", "centre_res2_random",
         "whole_res0", "whole_res2")
DEBUG_SEEDS = tuple(range(100, 105))
FINAL_SEEDS = tuple(range(200, 230))

# Control videos
N_DOTS, DOT_SIZE, DOT_STEP = 140, 3, 3

# Judges and the squared correlation each must exceed (PLAN.md, sections 5 and 7)
MAIN_JUDGE = "judge_Simple3DConvNet5_seed42"
CHECK_JUDGES = {"C_second_seed": "judge_Simple3DConvNet5_seed43",
                "D_other_design": "judge_Simple3DConvNet3_seed42"}
JUDGE_GATES = {"judge_Simple3DConvNet5_seed42": 0.30,
               "judge_Simple3DConvNet5_seed43": 0.30,
               "judge_Simple3DConvNet3_seed42": 0.25}
