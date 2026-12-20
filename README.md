# Diplomacy Cicero and Diplodocus

This code contains checkpoints and training code for the following papers:

* ["Human-Level Play in the Game of Diplomacy by Combining Language Models with Strategic Reasoning"](https://www.science.org/doi/10.1126/science.ade9097) published in Science, November 2022.
* ["Mastering the Game of No-Press Diplomacy via Human-Regularized Reinforcement Learning and Planning"](https://arxiv.org/abs/2210.05492) accepted to ICLR 2023.

### Code
A very brief orientation:
- Most of the language modeling and generation code is in [parlai_diplomacy](parlai_diplomacy), and leverages the [ParlAI framework](https://github.com/facebookresearch/ParlAI) for running and finetuning the language models involved.
- Within the [agents](fairdiplomacy/agents) directory, the central logic for Cicero's strategic planning lives [here](fairdiplomacy/agents/br_corr_bilateral_search.py) and [here](fairdiplomacy/agents/bqre1p_agent.py). The latter also contains the core logic for Diplodocus's strategic planning. "bqre1p" was the internal dev name for DiL-piKL, and "br_corr_bilateral" the internal dev name for Cicero's bilateral and correlated planning components.
- The dialogue-free model architectures for RL are [here](fairdiplomacy/models/base_strategy_model/base_strategy_model.py), and the bulk of the training logic lives [here](fairdiplomacy/models/base_strategy_model/train_sl.py)
- The RL training code for both Cicero and Diplodocus is [here](fairdiplomacy/selfplay)
- The [conf](conf) directory contains various configs for Cicero, Diplodocus, benchmark agents, and training configs for RL.
- A separately licensed subfolder of this repo [here](fairdiplomacy_external) contains some utilities for visually rendering games, or connecting agents to be run online.

### Game info
Diplomacy is a strategic board game set in 1914 Europe.
The board is divided into fifty-six land regions and nineteen sea regions.
Forty-two of the land regions are divided among the seven Great Powers of the game: Austria-Hungary, England, France, Germany, Italy, Russia, and Turkey.
The remaining fourteen land regions are neutral at the start of the game.

Each power controls some regions and some units.
The number of the units controlled depends on the number of the controlled key regions called Supply Centers (SCs).
Simply put, more SCs means more units.
The goal of the game is to control more than half of all SCs by moving units into these regions and convincing other players to support you.

You can find the full rules [here](https://en.wikibooks.org/wiki/Diplomacy/Rules).
To get the game's spirit, watch [some](https://www.youtube.com/c/diplostrats) [games](https://www.youtube.com/playlist?list=PLmbDtCxqXA5CyFoBmB5dJHHOHeLQ0Nd-Y) with comments.
You can play the game online on [webDiplomacy](https://webdiplomacy.net/) either against bots or humans.

### Installation

Most of the code of the project implemented in Python with some parts in C++. The snippet below show how to install and build all required components within a conda environment on Ubuntu system. You would need C++ compiler with C++11 support. We use gcc 9.4.

```
# Clone the repo with submodules:
git clone --recursive git@github.com:facebookresearch/diplomacy_cicero.git diplomacy_cicero
cd diplomacy_cicero

# Apt installs
apt-get install -y wget bzip2 ca-certificates curl git build-essential clang-format-8 git wget cmake build-essential autoconf libtool pkg-config libgoogle-glog-dev

# Install conda
wget --quiet https://repo.anaconda.com/miniconda/Miniconda3-4.7.10-Linux-x86_64.sh -O ~/miniconda.sh
/bin/bash ~/miniconda.sh -b

# Create conda env
conda create --yes -n diplomacy_cicero python=3.7
conda activate diplomacy_cicero

# Install pytorch, pybind11
conda install --yes pytorch=1.7.1 torchvision cudatoolkit=11.0 -c pytorch
conda install --yes pybind11

# Install go for boringssl in grpc
# We have some hacky patching code for protobuf that is not guaranteed
# to work on versions other than this.
conda install --yes go protobuf=3.19.1

# Install python requirements
pip install -r requirements.txt

# Local pip installs
pip install -e ./thirdparty/github/fairinternal/postman/nest/
# NOTE: Postman here links against pytorch for tensors, for this to work you may
# need to separately have installed cuda 11 on your own.
pip install -e ./thirdparty/github/fairinternal/postman/postman/
pip install -e . -vv

# Make
make

# Run unit tests
make test_fast
```

After each pull it's recommended to run `make` to re-compile internal C++ and protobuf code.

### Installation with uv (instead of conda)

The commands below replace the conda snippet above with [uv](https://docs.astral.sh/uv/). They differ from it in a few ways:

- **Python 3.8 instead of 3.7**, because recent versions of uv no longer provide Python 3.7 downloads.
- **`protoc` and Go do not come from PyPI.** `protoc` is unpacked into the virtual environment, and Go is installed with apt.
- **The C++ code is compiled against the CPU build of PyTorch**, which is then swapped for the CUDA 11.0 build of the same version. Compiling directly against the CUDA build requires a system-wide CUDA toolkit and cuDNN.

```
# Clone the repo with submodules:
git clone --recursive git@github.com:facebookresearch/diplomacy_cicero.git diplomacy_cicero
cd diplomacy_cicero
# (in an existing clone, run instead: git submodule update --init --recursive)

# Apt installs
sudo apt-get install -y git curl unzip build-essential autoconf libtool pkg-config libgoogle-glog-dev golang-go

# Install uv, if you do not have it already
curl -LsSf https://astral.sh/uv/install.sh | sh

# Create and activate the virtual environment
uv venv --python 3.8
source .venv/bin/activate

# Install pytorch (CPU build, needed for compiling)
uv pip install "torch==1.7.1+cpu" "torchvision==0.8.2+cpu" -f https://download.pytorch.org/whl/torch_stable.html

# Install python requirements and build tools, at the exact versions that were tested
uv pip install -r requirements.lock.txt

# Install protoc into the virtual environment (must match the protobuf version in requirements.txt)
curl -fLo protoc.zip https://github.com/protocolbuffers/protobuf/releases/download/v3.19.1/protoc-3.19.1-linux-x86_64.zip
unzip -o protoc.zip 'bin/*' 'include/*' -d .venv
rm protoc.zip

# Make cmake find the Python used by the virtual environment, rather than the system one
export CMAKE_PREFIX_PATH=$(python -c "import sys; print(sys.base_prefix)")
# Needed by recent versions of gcc
export CXXFLAGS="-include cstdint -include stdexcept -Wno-error=maybe-uninitialized"

# Local installs. The explicit `make` is required: without it, installing
# postman succeeds but silently leaves out its C++ extension.
uv pip install --no-build-isolation -e ./thirdparty/github/fairinternal/postman/nest/
make -C thirdparty/github/fairinternal/postman compile_slow
uv pip install --no-build-isolation -e ./thirdparty/github/fairinternal/postman/postman/
uv pip install --no-build-isolation -e .

# Make
make

# Run unit tests
make test_fast

# If you have an NVIDIA GPU, switch to the CUDA build of pytorch
uv pip install "torch==1.7.1+cu110" "torchvision==0.8.2+cu110" -f https://download.pytorch.org/whl/torch_stable.html
```

In later sessions, only `source .venv/bin/activate` is needed. Where the rest of the documentation says `pip install`, use `uv pip install`.

`make`, and therefore `make test_fast`, fails with a cuDNN error while the CUDA build of PyTorch is installed. To recompile, e.g. after a pull, reinstall the CPU build, set the two `export` variables again, run `make`, and switch back to the CUDA build. To run the unit tests without recompiling, use `python -m pytest heyhi/ fairdiplomacy/ parlai_diplomacy/ unit_tests/`.

These steps were tested on Ubuntu 26.04 (x86_64) with gcc 15.2 and uv 0.11.7.

[requirements.lock.txt](requirements.lock.txt) lists the exact version of every package except PyTorch. To regenerate it after changing `requirements.txt`, install with the command below instead, then run `uv pip freeze --exclude-editable`, leaving out `torch` and `torchvision`.

```
# pillow: later versions are incompatible with the numpy version we pin.
# cmake: recent versions order the -std flags differently, which breaks the postman build.
uv pip install -r requirements.txt "pillow==9.5.0" "cmake==3.22.*" "pybind11[global]==2.6.2"
```

### Docker image

The [Dockerfile](Dockerfile) runs the same steps, including the unit tests, and produces an image that contains Python 3.8, all packages and the compiled extensions:

```
docker build -t diplomacy_cicero .
# or, without CUDA:
docker build -t diplomacy_cicero:cpu --build-arg TORCH_BUILD=cpu .
```

The model weights are not part of the image. Download them into `./models` (see below) and mount that directory. Using the GPU requires the [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html):

```
docker run --rm -it --gpus all --shm-size=8g -v "$PWD/models:/opt/cicero/models" diplomacy_cicero
```

To check that the GPU is usable from the container:

```
docker run --rm --gpus all diplomacy_cicero python -c "import torch; print(torch.ones(3).cuda())"
```

**If Docker was installed as a snap** (`snap list docker`), the snap provides its own copy of the NVIDIA Container Toolkit, and `--runtime nvidia` must be added to the `docker run` commands above. If they fail with `libnvidia-ml.so.1: cannot open shared object file` or an unknown `nvidia` runtime, look at the log of the snap's GPU setup service:

```
journalctl -u snap.docker.nvidia-container-toolkit.service
```

If it says `NVIDIA hardware not found` although `nvidia-smi` works on the host, run the setup without the hardware check. Restarting Docker stops all running containers:

```
sudo snap run --shell docker.nvidia-container-toolkit -c '. $SNAP/usr/share/nvidia-container-toolkit/lib; ensure_nvidia_data_dirs; cdi_generate && nvidia_runtime_config && docker_runtime_configure'
sudo snap restart docker
```

This was needed with version 29.10.0 of the Docker snap on Ubuntu 26.04. It probably has to be repeated after an update of the NVIDIA driver.

Building the image downloads packages from several sites, some of which may disappear. To be able to run this code in the future, keep the image itself and not only the Dockerfile:

```
docker save diplomacy_cicero | gzip > diplomacy_cicero.tar.gz   # restore with: docker load -i diplomacy_cicero.tar.gz
```

### Downloading model files

The password for the model files is the following: `dbEmG*yo@fuWzb79cx_pN7.TRm4cqk`. Run `bash bin/download_model_files.sh <PASSWORD>`. This will download and decrypt all relevant model files into `./models`. This might take awhile. Please note the model files have their own license (CC-by-NC 4.0) separate from the code in this repository. More details on this [can be found below](#license-for-model-weights).

### Accessing Cicero's experiment games

JSON data and visualizations for games that Cicero played in are located in [data/cicero_redacted_games](data/cicero_redacted_games). Only conversations with players who have consented to having their dialogue released are included. Please refer to the (separately-licensed) [fairdiplomacy_external](fairdiplomacy_external) subdirectory for details on HTML visualizations.

### Getting started

The front-end for most tasks is `run.py`, which can run various tasks specified by a protobuf config. The config schema can be found at `conf/conf.proto`, and example configs for different tasks can be found in the `conf` folder. This can be used for most tasks (except training parlai models): training no-press models, comparing agents, profiling things, launching an agent on webdip, etc.

The config specification framework, called HeyHi, [is explained here](heyhi/README.md)

A core abstraction is an `Agent`, which is specified by an `Agent` config whose schema lives in `conf/agents.proto`.

### Simulating games between agents

To simulate 1v6 games between a pair of agents, you can run the `compare_agents` task. For example, to play one Cicero agent as Turkey against six full-press imitation agents, you can run

`python run.py --adhoc --cfg conf/c01_ag_cmp/cmp.prototxt Iagent_one=agents/cicero.prototxt Iagent_six=agents/ablations/cicero_imitation_only.prototxt power_one=TURKEY`

If you don't have sufficient memory to load two agents, you can load a single agent in self-play with the `use_shard_agent=1` flag:

`python run.py --adhoc --cfg conf/c01_ag_cmp/cmp.prototxt Iagent_one=agents/cicero.prototxt use_shared_agent=1 power_one=TURKEY`

### Trying Cicero's dialogue model

The full Cicero agent loads many language models at once and needs much more than 8 GB of GPU memory. To try its dialogue model alone, without planning and without message filters, use `cicero_reply`. It needs about 6 GB of GPU memory, 16 GB of RAM while loading, and the model files.

You give it a position, a message to answer and a plan, i.e. the orders that Cicero intends to play and those it expects from the other power. Cicero normally computes this plan itself. The plan must cover both powers, from the current phase to the next movement phase:

```
python -m parlai_diplomacy.scripts.cicero_reply --power ENGLAND --to FRANCE -n 3 \
    --message "Shall we agree to keep the English Channel empty?" \
    --plan "S1901M ENGLAND: A LVP - YOR, F LON - ENG, F EDI - NTH" \
    --plan "S1901M FRANCE: A PAR - BUR, A MAR - SPA, F BRE - MAO" \
    --plan "F1901M ENGLAND: A YOR - BEL VIA, F ENG - BRE, F NTH C A YOR - BEL" \
    --plan "F1901M FRANCE: A BUR - BEL, A SPA - POR, F MAO H"
```

By default, the position is the start of a new game. Use `--game` and `--phase` for another one, e.g. `--game data/example_fullpress_game.json --phase S1902M`; the messages of that game are taken into account. Use `--help` to see all options.

### Training models in RL

To run the training for Cicero and/or Diplodocus:

```
python run.py —adhoc —cfg conf/c04_exploit/research_20221001_paper_cicero.prototxt launcher.slurm.num_gpus=256

python run.py —adhoc —cfg conf/c04_exploit/research_20221001_paper_diplodocus_high.prototxt launcher.slurm.num_gpus=256
```

The above training commands are designed for running on an appropriately configured Slurm cluster with a fast cross-machine shared filesystem. One can also instead pass `launcher.local.use_local=true` to run them on locally, e.g. on an individual 8-GPU-or-more GPU machine but training may be very slow.

### Other tasks
See [here](fairdiplomacy_external) for some separately-licensed code for rendering game jsons with HTML, as well as connecting agents to run on [webdiplomacy.net](https://webdiplomacy.net).

### Supervised training of baseline models
Supervised training and/or behavioral cloning for various dialogue-conditional models as well as pre-RL baseline dialogue-free models involves some of the scripts in [parlai_diplomacy](parlai_diplomacy) via the ParlAI framework, and on the dialogue-free side, some of the configs [conf/c02_sup_train](conf/c02_sup_train) and [train_sl.py](fairdiplomacy/models/base_strategy_model/train_sl.py). However the dataset of human games and/or dialogue is NOT available here, so the relevant code and configs are likely to be of limited use. They are provided here mostly as documentation for posterity.

However, as mentioned above pre-trained models are available, and with sufficient compute power, re-running the RL on top of these pre-trained models is also possible without any external game data.


### Pre-commit hooks

Run `pre-commit install` to install pre-commit hooks that will auto-format python code before commiting it.

Or you can do this manually. Use [black](https://github.com/psf/black) auto-formatter to format all python code.
For protobufs use `clang-format-8 conf/*.proto -i`.

### Tests

To run tests locally run `make test`.

We have 2 level of tests: fast, unit tests (run with `make test_fast`) and slow, integration tests (run with `make test_integration`).
The latter aims to use the same entry point as users do, i.e., `run.py` for the HeyHi part and `diplom` for the ParlAi.

We use `pytest` to run and discover tests. Some useful [pytest](https://docs.pytest.org/en/stable/) commands.

To run all tests in your current directory, simply run:
```
pytest
```

To run tests from a specific file, run:
```
pytest <filepath>
```

To use name-based filtering to run tests, use the flag `-k`. For example, to only run tests with `parlai` in the name, run:
```
pytest -k parlai
```

For verbose testing logs, use `-v`:
```
pytest -v -k parlai
```

To print the output from a test or set of tests, use `-s`; this also allows you to set breakpoints:
```
pytest -s
```

To view the durations of all tests, run with the flag `--durations=0`, e.g.:
```
pytest --durations=0 unit_tests/
```

## License for Code
The following license, which is also available [here](LICENSE.md), covers the content in this repo *except* for the [fairdiplomacy_external](fairdiplomacy_external) directory. The content of fairdiplomacy_external is separately licenced under a version of the AGPL, see the license file within that directory for details.

```
(covers this repo except for the fairdiplomacy_external directory)
MIT License

Copyright (c) Meta, Inc. and its affiliates.

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## License for Model Weights

We are releasing model weights under a separate license: [CC-BY-NC (version 4.0)](https://creativecommons.org/licenses/by-nc/4.0/legalcode). This license is copied into this repository for convenience: [LICENSE_FOR_MODEL_WEIGHTS.txt](LICENSE_FOR_MODEL_WEIGHTS.txt).
