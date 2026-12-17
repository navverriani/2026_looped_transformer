# Looped Transformer

This repo provides a full setup for looped Transformer experiments.

The setup is based on:

* [Sisyphus workflow manager](https://github.com/rwth-i6/sisyphus).
  Job classes define individual workflow steps, such as training a model, or evaluating a model,
  or preparing data, etc.
  Sisyphus manages dependencies between jobs, and can run jobs locally or on a cluster (e.g. via [Slurm](https://github.com/SchedMD/slurm)).
* Existing Sisyphus recipes / job classes from
  [i6_core](https://github.com/rwth-i6/i6_core),
  [i6_experiments](https://github.com/rwth-i6/i6_experiments).
* [RETURNN](https://github.com/rwth-i6/returnn).
  The main deep learning framework used in this setup,
  based on [PyTorch](https://pytorch.org/),
  providing `Tensor` with named dimensions (`Dim` objects),
  and many high-level modules for Transformers and other neural network architectures.
  We derive our code (modeling, training, decoding, recipes) from existing example code.


## Report

`paper/report.pdf` is the report of the project (EPFL CS-433, project 2):
looped Conformer encoders for speech recognition under a fixed training budget of 25 h on one GPU.
Its sources are `paper/report.tex` and `paper/appendix.tex`, and `paper/README.md` describes how its tables,
plots and quoted numbers are generated from the outputs of the experiments.


## Code organization

```text
src/looped_transformer_2026/
├── encoder.py        # LoopEncoder: groups of blocks with passes, CTC loss after every pass,
│                     #   self-conditioning, prelude injection, pass embedding, truncated backpropagation
├── configs.py        # all model and training settings (baseline Conformer, loop encoder, Transformer++, training config)
├── train.py          # train(): training with a budget of hours, recog(): greedy CTC, AED rescoring, joint AED+CTC search
├── jobs/
│   ├── epoch_time.py     # job 1 of the budget protocol: two epochs of the exact config, time of the second one
│   └── train_budget.py   # job 2: number of epochs from this time, then the training
├── rope_attention.py     # self-attention with RoPE on a fraction of each head
├── loop_aed_model.py     # AED model whose encoder feeds its CTC prediction back (self-conditioning)
├── looped_encoder.py, looped_aed_model.py, looped_ctc_model.py
│                         # looped encoder with depth conditioning (LARM) and its models, used in the runs on Kuma
└── sis_recipe/           # the experiments, one Sisyphus recipe per person and cluster
    ├── looped_transformer_david.py           # the 25 encoders on LibriSpeech and on Loquacious, tables of the report
    ├── looped_transformer_oleksandr.py       # looped encoders with half the parameters at equal compute
    ├── looped_transformer_oleksandr_kuma.py  # the same on one L40S of the Kuma cluster (the runs of the report)
    ├── looped_transformer_oleksandr_feedback.py  # variants of the feedback and the state between the passes (one H100),
    │                                         #   guide: experiment_notes/oleksandr_feedback.md
    ├── looped_transformer_oleksandr_feedback_test.py  # short test of these on one L40S of Kuma
    ├── looped_transformer_david_kuma.py, looped_transformer_david_fzj.py,
    │   looped_transformer_albert.py, looped_transformer_taha.py   # further recipes, not used for the report
    └── aed_base.py, ctc.py                   # first baselines of the project
tests/                # unit tests of the encoders, the models and RoPE (pytest)
experiment_notes/     # notes and result tables per person
paper/                # report, slides, and the scripts that generate their tables and plots
requirements.txt      # Python packages
```

Branch `maze` has additional maze experiments that are not part of the report:
`src/looped_transformer_2026/maze/` (path marking on grids, passes at test time),
`src/looped_transformer_2026/flexmaze/` with `sis_recipe/flexmaze_taha.py` (maze benchmark of FlexMDM),
their tests, and the notes `experiment_notes/taha.md` and `experiment_notes/taha_flexmaze.md`.


## Reproducing the results

1. Follow "Setup" below, with the packages of `requirements.txt`.
2. Speech recognition on LibriSpeech and Loquacious (the main table of the report and its appendix tables):

   ```shell
   python ./sis manager recipe/looped_transformer_2026/sis_recipe/looped_transformer_david.py
   ```

   This one graph prepares the data, measures the epoch time of every model, trains it for 25 h on one GPU,
   runs the three searches, scores them with sclite, and registers the tables as outputs
   (`output/tables-data-preview/`).
   Data preparation is part of the graph:
   the dataset jobs of i6_experiments prepare LibriSpeech and Loquacious and the SentencePiece vocabulary.
   No data and no checkpoints are stored in this repository:
   both corpora are public (LibriSpeech: https://www.openslr.org/12,
   Loquacious: https://huggingface.co/datasets/speechbrain/LoquaciousSet),
   and one checkpoint of an encoder with 389M parameters is far above the file size limit of GitHub.
   Every checkpoint is reproduced by the graph above.
   One training runs for 25 h on one NVIDIA H100 (about 50 GB of GPU memory in use), and there are 50 trainings.
3. Half the parameters at equal compute (one L40S, 55 h per model):
   `sis_recipe/looped_transformer_oleksandr_kuma.py`, started the same way.
   Its results are in `experiment_notes/oleksandr.md`.
4. Maze experiments: branch `maze`,
   `PYTHONPATH=src python -m looped_transformer_2026.maze.train --exp all` (runs on a laptop),
   and `sis_recipe/flexmaze_taha.py` for the maze benchmark of FlexMDM.
   Their results are in `experiment_notes/taha.md` and `experiment_notes/taha_flexmaze.md`.
5. Report: `make -C paper` builds the PDFs from the data in `paper/tables-data/`.
   `paper/README.md` describes the scripts between the outputs of the experiments and the tables.
6. Tests: `pytest tests/` with RETURNN, Sisyphus, the recipe folder and `src/` on the Python path, in the setup directory:
   `PYTHONPATH=tools/returnn:tools/sisyphus:recipe:repos/2026_looped_transformer/src pytest repos/2026_looped_transformer/tests`.
   They need a recent RETURNN checkout (we used the master branch of 2026-11-20).
   One test compares with `x-transformers` and is skipped if this package is not installed.


## Usage

In the setup directory (see setup below), run:

```shell
python ./sis manager recipe/looped_transformer_2026/sis_recipe/<recipe_name>.py
```

where `<recipe_name>` is one of the recipes provided in `src/looped_transformer_2026/sis_recipe/`.

## Setup dir structure

The setup directory should have the following structure after following the setup instructions below:

```text
<setup_name>
├── README.md
├── .gitignore
├── sis  -> tools/sisyphus/sis
├── work -> <some work directory on a fast file system>  # all jobs live here
├── alias/   # created and populated by sisyphus. contains symlinks to jobs
├── output/  # created and populated by sisyphus. contains symlinks to job outputs
├── tools/
│   ├── sisyphus/  # git clone of https://github.com/rwth-i6/sisyphus
│   └── returnn/   # git clone of https://github.com/rwth-i6/returnn
├── repos/
│   └── 2026_looped_transformer/  # git clone of this repo
├── recipe/
│   ├── looped_transformer_2026 -> ../repos/2026_looped_transformer/src/looped_transformer_2026
│   ├── i6_core/         # git clone of https://github.com/rwth-i6/i6_core
│   ├── i6_experiments/  # git clone of https://github.com/rwth-i6/i6_experiments
│   └── returnn_common/  # git clone of https://github.com/rwth-i6/returnn_common
└── ...
```

## Setup

1. Create the new setup folder in your user directory, typically like `~/setups/<setup_name>` or `~/experiments/<setup_name>`. This will be your new setup root directory.
```shell
mkdir ~/experiments/<setup_name>
cd ~/experiments/<setup_name>
```

Optional: The setup directory should be a Git repo itself,
to keep track of the changes. You can do now:

```shell
git init .
edit README.md  # write a short description about your setup
git add README.md
git commit . -m initial

# some initial content for gitignore
cat << EOF > .gitignore
/output
/alias
/tools
/recipe
.*.swp
*.pyc
__pycache__
.idea
*.history*
.directory
EOF
git add .gitignore
git commit .gitignore -m gitignore
```

2. Create a new work folder under a "work" file system and link this as `work` into the Sisyphus setup root (`~/experiments/<setup_name>`).
```shell
mkdir -p /work/<project>/<username>/sisyphus_work_dirs/<setup_name>
ln -s /work/<project>/<username>/sisyphus_work_dirs/<setup_name> work
```

3. Create a recipe folder in the Sisyphus setup root (`~/experiments/<setup_name>`) and clone the necessary recipe repositories:
```shell
mkdir recipe

git clone git@github.com:rwth-i6/i6_core.git recipe/i6_core
git clone git@github.com:rwth-i6/i6_experiments.git recipe/i6_experiments
git clone git@github.com:rwth-i6/returnn_common.git recipe/returnn_common

mkdir repos
git clone <looped-transformer-repo-url> repos/2026_looped_transformer
ln -s ../repos/2026_looped_transformer/src/looped_transformer_2026 recipe/looped_transformer_2026
```

If the access is denied for the Github repositories, you need to add your public ssh key (usually `~/.ssh/id_rsa.pub`) to your Github account.
This can be done by pasting the content (displayed with `cat ~/.ssh/id_rsa.pub`) into your Github key settings.
More information on adding keys to a Github account can be found [here](https://docs.github.com/en/github/authenticating-to-github/connecting-to-github-with-ssh/adding-a-new-ssh-key-to-your-github-account).

4. Setup Sisyphus and other setup-wide tools.

```shell
mkdir tools

git clone git@github.com:rwth-i6/sisyphus.git tools/sisyphus
ln -s tools/sisyphus/sis

git clone git@github.com:rwth-i6/returnn.git tools/returnn
```

5. Add a `settings.py` with Sisyphus settings. For example:

```python
import os
import sys

_root_dir = os.path.dirname(os.path.abspath(__file__))

RETURNN_PYTHON_EXE = sys.executable
RETURNN_ROOT = _root_dir + "/tools/returnn"
sys.path.insert(0, RETURNN_ROOT)

VERBOSE_TRACEBACK_TYPE = 'better_exchook'
USE_SIGNAL_HANDLERS = True

def engine():
    from sisyphus.engine import EngineSelector
    from sisyphus.localengine import LocalEngine
    from sisyphus.simple_linux_utility_for_resource_management_engine import (
        SimpleLinuxUtilityForResourceManagementEngine,  # Slurm
    )
    # Other engines are available, see sisyphus documentation.

    return EngineSelector(
        engines={
            "short": LocalEngine(cpus=8),
            "local": LocalEngine(cpus=8, gpus=1),
            "slurm": SimpleLinuxUtilityForResourceManagementEngine(
                default_rqmt={"cpu": 4, "mem": "1G", "gpu": 0, "time": 1}
            ),
        },
        default_engine="local",  # or "slurm" ...
    )

```

You should adapt this file.
This file is loaded via sisyphus.global_settings.py,
update_global_settings_from_file specifically.
See [Sisyphus documentation](https://sisyphus-workflow-manager.readthedocs.io/).

6. Create some Python environment.
You can use `virtualenv` or `conda` or other tools.
We tested our setup with PyTorch 2.5.1.
For the results of the report we used Python 3.12 and PyTorch 2.12.1.
Install missing dependencies (`pip install -r requirements.txt`):
```text
numpy
torch
torchaudio
torchcodec
datasets
psutil
sentencepiece
dm-tree
h5py
flask
soundfile
librosa
resampy
ipython
better_exchook
lovely_tensors
background_zmq_ipython
```
