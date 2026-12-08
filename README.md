# Interaction of Memory Networks and PPO Update Rules in UAV Search and Rescue Under Partial Observability

Code for the paper *"Interaction of Memory Networks and PPO Update Rules in UAV Search and Rescue Under Partial Observability"*
(A. Pandey, T. Alladi, F. R. Yu).

- Article: [to be added]
- Data, training logs, trained policies and videos (Zenodo): [doi.org/10.5281/zenodo.24972207](https://doi.org/10.5281/zenodo.24972207)

This repository holds only our own code. It is an add-on to [Isaac Lab](https://github.com/isaac-sim/IsaacLab), which
you install separately. The files sit at the same paths as in an Isaac Lab checkout, so copying them into one is
the whole installation. The code adds a search-and-rescue task for a Crazyflie-sized quadrotor, a PPO
implementation with dual-clip PPO and a schedule for the GAE parameter λ, five memory networks matched in trainable weights, and
every script used to train, test and plot the results of the article. All results come from simulation in
Isaac Sim 5.1.

[![Test episode: the six policy networks trained with DC-λ on one test layout](media/test_episode.jpg)](media/test_episode.mp4)

**Test episode** ([`media/test_episode.mp4`](media/test_episode.mp4), 15 s): the six policy networks trained with
DC-λ, each the seed closest to the median of its cell, on the test condition `t_mod06` (9 victims, gusts, missed and
false detections, sensor dropouts, position fixes 2 to 6 s apart) with the altitude limit of the main results, on
one layout at 4× speed. The blue sphere is the UAV and the dotted line its path, victims turn from red to green when
the UAV confirms them, and the yellow line is the edge of the search area. One episode shows how the policies fly
but says nothing about their performance, which the article measures over 512 episodes per policy and condition.

[![Training progress: the GRU trained with DC-λ at six checkpoints](media/training_progress.jpg)](media/training_progress.mp4)

**Training progress** ([`media/training_progress.mp4`](media/training_progress.mp4), 20 s): the GRU trained with
DC-λ replayed at the checkpoints of iterations 0, 100, 250, 500, 1000 and 1499 on the training mission `t_easy01`
(3 victims) at 2× speed. The untrained policy crashes within seconds, while every later checkpoint flies loops
over the area and confirms all three victims. All 12 policies, with the mean action and with sampled actions, are in
`training_videos.zip` on Zenodo.

Both videos are recorded with `scripts/uav_research/record_video.py` (see
[Testing the trained policies](#3-testing-the-trained-policies-gpu) and
[Recorded episodes and videos](#5-recorded-episodes-and-videos-gpu)).

## The study in short

A quadrotor searches a 12 m × 12 m area with obstacles for hidden victims and has to confirm each one. By design of
the benchmark, the position input is zero except at fixes that arrive only now and then, so a policy has to keep
track of how far it has moved since the last fix. A real flight controller would supply a fused position estimate,
which the article tests in idealized form as a control. We trained
six policy networks with four versions of PPO, five seeds each, and tested every policy on 46 conditions with
512 episodes per condition.

| Factor | Values (names used in the files) |
|---|---|
| Policy network | `mlp` (no memory), `gru`, `lstm`, `gtrxl`, `xlstm`, `mamba` |
| PPO version | `ppo` (standard), `dualclip` (dual-clip, c = 1.5), `lamsched` (λ from 0.90 to 0.98 over training), `dualclip_lamsched` (both, called DC-λ in the article) |

Standard PPO with the MLP is the usual "vanilla PPO". Every network is trained with every PPO version.

## Requirements

**Isaac Sim and Isaac Lab are not part of this repository.** They are installed separately, and `install.sh` does
it for you (section [2](#2-installing-isaac-sim-and-isaac-lab-with-this-code-gpu)): Isaac Sim 5.1.0 with pip and Isaac
Lab at commit `3d493f8a40c2e029d629b56fd1d45852563c34c9` (Isaac Lab version 2.3.0, `isaaclab` extension 0.47.7),
the commit our code was built on. Our files are then copied into that Isaac Lab folder.

| What you want to do | Needs |
|---|---|
| Figures and numbers of the article from the Zenodo data | any computer with bash and Python 3.11 (Linux or macOS; on Windows use WSL) and the packages of `scripts/uav_research/requirements_figures.txt`, no GPU, no Isaac Sim |
| Testing, training, recording episodes and videos | Ubuntu 22.04 or newer (GLIBC 2.35), an NVIDIA GPU with 16 GB or more and driver 570 or newer, conda, git, cmake and a C++ compiler, about 40 GB of disk, internet access for the first start of Isaac Sim (it downloads assets), Isaac Sim 5.1.0 and Isaac Lab as above |
| Running many jobs at once with the launchers | as above, plus 32 GB RAM. Each test and recording job is started with a memory and time limit through `systemd-run --user` (a normal Ubuntu desktop or server login has it); without it these jobs run without the limits. Training jobs are watched by `ram_watchdog.sh`, which stops the largest job if free memory runs low, and are then resumed. `GPUS="0 1"` selects the GPUs (default: all) |
| Blender videos (optional, no result uses them) | Blender 4.5 LTS with Cycles on an NVIDIA GPU, the free CC0 assets of `scripts/uav_research/fetch_blender_assets.py` (Poly Haven textures and models, Blender Studio Human Base Meshes v1.4.1) and the Lato fonts (`sudo apt install fonts-lato`) |

Video encoding uses the ffmpeg that comes with the Python package `imageio-ffmpeg`, which Isaac Lab installs, so no
system ffmpeg is needed.

Our setup, used for every run of the article (`ENVIRONMENT.md` lists the exact versions):

| | |
|---|---|
| OS | Ubuntu 22.04 |
| Simulator | Isaac Sim 5.1.0 (pip), Isaac Lab at commit `3d493f8a40c2e029d629b56fd1d45852563c34c9` |
| Python | 3.11.14 in conda, PyTorch 2.7.0 with CUDA 12.8, rsl-rl-lib 3.0.1, tensordict 0.12.4 |
| Hardware | 2 × NVIDIA RTX 4000 SFF Ada (20 GB), driver 580, 32 GB RAM |

## Two ways to reproduce

Everything in the Zenodo record was made with the code in this repository. You can either download it or make it
again yourself.

**A. With the Zenodo data (no training).** Download the archives you need and unzip them in the root of the Isaac
Lab folder (or of this repository for step 1 alone), always with `unzip -n`. `training_logs.zip` and
`trained_policies.zip` share the configuration files of the runs, and `-n` keeps the first copy instead of asking.
The seven archives are 9.7 GB together, and step 1 needs only the first two (0.35 GB).

Every file of the Zenodo record can be downloaded on its own: in the browser with the Download button next to the file
in the Files section of the record page, or from the command line, for example the files of step 1:

```bash
R=24972207     # Zenodo record of the data, DOI 10.5281/zenodo.24972207
for f in figure_inputs.zip training_logs.zip SHA256SUMS.txt; do
  wget -c -O "$f" "https://zenodo.org/records/$R/files/$f?download=1"
done
```

For any other archive, put its file name in the list. `wget -c` can continue an interrupted download. Download
`SHA256SUMS.txt` with the archives and check the downloads in the download folder:

```bash
sha256sum -c SHA256SUMS.txt --ignore-missing     # macOS: shasum -a 256 -c SHA256SUMS.txt
```

Each complete and unchanged archive prints `OK`; `--ignore-missing` skips the archives you did not download. A
`FAILED` archive is incomplete or damaged and has to be downloaded again.

| Step | Zenodo archives | Download | Unzipped | Time |
|---|---|---|---|---|
| [1. Figures and numbers of the article](#1-figures-and-numbers-of-the-article-cpu-only) | `figure_inputs.zip`, `training_logs.zip` | 0.35 GB | 0.89 GB | 20 min on a CPU |
| [3. Test the trained policies again, or watch them fly](#3-testing-the-trained-policies-gpu) | `trained_policies.zip` | 0.78 GB | 0.78 GB | 2 min per policy and condition |
| [5. Record episodes and videos again](#5-recorded-episodes-and-videos-gpu) | `trained_policies.zip` (and `training_videos.zip` for the intermediate checkpoints) | 0.78 GB (+ 1.24 GB) | the same | hours |

The other archives hold results that no script reads again: `test_per_episode.zip` (one record per test episode,
0.88 GB), `episode_maps_videos.zip` (maps, GIFs and Isaac Sim videos of all 46 conditions, 5.84 GB), `training_videos.zip`
(1.24 GB) and `blender_videos.zip` (0.64 GB). Unzipped, the archives take about as much space as the downloads, 10.3 GB for all seven (only `training_logs.zip`
grows, from 0.20 to 0.73 GB). Keeping the zip files as well needs about twice that space.

**B. From this repository only (no Zenodo).** Every Zenodo archive can be made again from this code, in the order of
section [6](#6-everything-from-this-repository-only). This takes several weeks on two GPUs: training the 215
policies alone needs about 1,100 to 1,200 GPU hours, and the tests and recordings add several hundred more. A new
training run gives a different policy than ours, even with the same seed, because GPU simulation is not
bit-for-bit deterministic. Your results should agree with the article within the reported uncertainty, not to the
last digit.

| Zenodo archive | Made again by | Written to |
|---|---|---|
| `training_logs.zip`, `trained_policies.zip` | training: `run_batch.sh all`, `run_batch.sh controls`, `run_controls_abc.sh`, `run_controls_2.sh`, `run_controls_3.sh`, `run_controls_4.sh` | `logs/rsl_rl/` |
| `figure_inputs.zip`, test tables | the same launchers, `run_limiter_retest.sh` and `run_probe.sh` | `logs/eval/test_without_limit`, `test_main`, `test_controls_2` to `test_controls_4` |
| `figure_inputs.zip`, recorded episodes | `make_arena12_episodes_videos.sh` (12 policies), then `add_controls_episodes_videos.sh` (B and C) | `logs/analysis/episodes_videos/<condition>/raw/` |
| `figure_inputs.zip`, Fig. 1 frame | `run_fig1_isaac.sh` | `logs/analysis/fig1_frame/` |
| `test_per_episode.zip` | every test launcher (`--per_episode`) | `logs/eval/<test folder>/testseed6/episodes/` |
| `episode_maps_videos.zip` | `make_arena12_episodes_videos.sh`, then `add_controls_episodes_videos.sh` | `logs/analysis/episodes_videos/` |
| `training_videos.zip` | `make_training_videos.sh` (training saves a checkpoint every 50 iterations) | `logs/analysis/training_videos/` |
| `blender_videos.zip` | `make_blender_videos.sh` | `logs/analysis/blender_video/`, `blender_warehouse/` |

All launchers are in `scripts/uav_research/`. `python scripts/uav_research/make_zenodo_package.py <folder>` packs the
results into the same seven archives.

## 1. Figures and numbers of the article (CPU only)

The figures and the numbers quoted in the article are computed from logged data.

1. Clone this repository. Download `figure_inputs.zip`, `training_logs.zip` and `SHA256SUMS.txt` from the Zenodo
   record, check the two archives, and unzip both in the root of the clone. Their files land in `logs/...`, where the
   scripts expect them.

   ```bash
   git clone https://github.com/anubhavml/UAVMemoryPPO_SAR.git && cd UAVMemoryPPO_SAR
   (cd <download folder> && sha256sum -c SHA256SUMS.txt --ignore-missing)    # both archives: OK
   unzip -n <download folder>/figure_inputs.zip && unzip -n <download folder>/training_logs.zip
   ```

2. Install Python 3.11 and the packages in `scripts/uav_research/requirements_figures.txt`, for example

   ```bash
   python3.11 -m venv .venv && source .venv/bin/activate
   pip install -r scripts/uav_research/requirements_figures.txt
   ```

3. Run

   ```bash
   bash scripts/uav_research/reproduce_arena12_paper.sh logs/analysis/paper_figures_check
   ```

Every figure of the article and of the supplementary material is written to
`logs/analysis/paper_figures_check/paper_figures/` under the file name used in the manuscript, and the numbers
quoted in the text go to `logs/analysis/paper_figures_check/NUMBERS.md`, with those of the control experiments in
`NUMBERS_controls_1.md` to `NUMBERS_controls_5.md` in the same folder. The scripts use fixed random seeds and
write no dates into the files. (A few seeds in the scripts, such as 20261023 in `make_tier_conditions.py`, look like dates.
They are arbitrary numbers, kept because the test conditions and results depend on them.) With the package versions in the requirements file the output is identical to the
published figures.
Most numbers in these files have three decimals. The two-decimal values in the article are rounded from the
unrounded estimates, so rounding the three-decimal values again can differ from the article by 0.01.

The same command works on your own results (way B). It reads the test tables in `logs/eval/`, the training logs in
`logs/rsl_rl/`, the recorded episodes in `logs/analysis/episodes_videos/` and the Fig. 1 frame in
`logs/analysis/fig1_frame/` (other folders with `EPI=<folder>` and `FIG1=<folder>` in front of the command).

## 2. Installing Isaac Sim and Isaac Lab with this code (GPU)

This repository holds only our own files, at the paths they have in Isaac Lab. They are copied into an Isaac Lab
checkout at the commit our code was built on. `install.sh` does all of it.

```bash
sudo apt install git cmake build-essential        # if not installed yet
# Miniconda, if conda is not installed yet: https://www.anaconda.com/docs/getting-started/miniconda/main
git clone https://github.com/anubhavml/UAVMemoryPPO_SAR.git
bash UAVMemoryPPO_SAR/install.sh                   # Isaac Lab goes to ./IsaacLab, or pass another folder
cd IsaacLab && source isaaclab_env.sh              # in every new terminal
```

**If you already have Isaac Sim or Isaac Lab:** `install.sh` installs the versions this code was built with. Pointed
at an existing environment or Isaac Lab folder, it switches the packages to these versions, checks out Isaac Lab
commit `3d493f8`, and replaces Isaac Lab's `train.py` and `play.py`. To keep your setup unchanged, let it create a new
folder (the default) and a new environment (`ENV_NAME=<name> bash install.sh`).

`install.sh` downloads about 15 GB and needs about 40 GB of disk space. It

1. checks the GPU driver, GLIBC, conda, git, cmake and the compiler,
2. creates the conda environment `env_isaaclab` with Python 3.11 and a libstdc++ that Isaac Sim accepts,
3. installs PyTorch 2.7.0 (CUDA 12.8) and Isaac Sim 5.1.0 with pip,
4. clones Isaac Lab and checks out commit `3d493f8a40c2e029d629b56fd1d45852563c34c9`,
5. copies `scripts/`, `source/` and `isaaclab_env.sh` of this repository into it, which adds our files and replaces
   Isaac Lab's `scripts/reinforcement_learning/rsl_rl/train.py` and `play.py` with versions that use our PPO and
   networks,
6. installs the Isaac Lab extensions with rsl-rl-lib 3.0.1, and changes one line of rsl-rl-lib so that it works with
   tensordict 0.12 (in `rsl_rl/utils/utils.py`, `if "policy" in obs:` becomes `if "policy" in obs.keys():`),
7. trains the GRU with DC-λ for 2 iterations in 64 environments as a check.

The first start of Isaac Sim loads its extensions, which takes up to 10 minutes, and asks you to accept the NVIDIA
Omniverse license agreement. Later starts take less than a minute. The script can be run again after an error. To
install by hand instead, run the commands of `install.sh` one by one. They follow the
[Isaac Lab pip installation guide](https://isaac-sim.github.io/IsaacLab/main/source/setup/installation/pip_installation.html).

`source isaaclab_env.sh` activates the environment and preloads its libstdc++. Without the preload, Isaac Sim stops
with an error about `GLIBCXX_3.4.31` on Ubuntu 22.04. GTrXL, xLSTM and Mamba are implemented in this repository,
so no further packages are needed. All commands below run from the Isaac Lab folder, after `source isaaclab_env.sh`.
The launchers in `scripts/uav_research/` also activate the environment themselves if it is not active.

## 3. Testing the trained policies (GPU)

Unzip `trained_policies.zip` from Zenodo in the Isaac Lab folder (`unzip -n`). It holds the final checkpoint
`model_1499.pt` of all 215 policies in `logs/rsl_rl/<experiment>/<network>_<version>_s<seed>/` (for the controls C, D
and E and for GRU+E, the run name has `_privpos`, `_fs120` or `_estpos` before `_s<seed>`).

Test one policy on one condition with the altitude limit used for the main results (about 2 minutes):

```bash
./isaaclab.sh -p scripts/uav_research/evaluate_sar.py --task Isaac-UAV-SAR-Arena12-Direct-v0 --condition t_mod06 \
    --set altitude_limit=4.9 altitude_limit_gain=2.0 --num_envs 512 --seed 6 \
    --runs logs/rsl_rl/sar_arena12_gru_dualclip_lamsched/gru_dualclip_lamsched_s1 \
    --checkpoint model_1499.pt --out results.csv --headless
```

`--runs` takes several run folders. The 46 test conditions of the article are defined in
`scripts/uav_research/evaluate_conditions.py`, and test seed 6 with 512 episodes is the protocol of the article.
To see a policy fly, record a video of 16 environments:

```bash
./isaaclab.sh -p scripts/uav_research/record_video.py --condition t_mod06 --set altitude_limit=4.9 altitude_limit_gain=2.0 \
    --agents "GRU, DC-λ@logs/rsl_rl/sar_arena12_gru_dualclip_lamsched/gru_dualclip_lamsched_s1" \
    --out videos --headless --enable_cameras
```

**Watching a policy live.** On a computer with a screen (not over a plain SSH connection), `play.py` opens the Isaac
Sim window and flies a trained policy in real time on the training mission, without the test-time altitude limit.
`--view follow` puts the camera about 2 m behind the UAV and moves it with the UAV; `--view arena` shows the whole
12 m search area instead (the Crazyflie is only about 9 cm wide, so in this view it is a small dot; zoom in with the
mouse). Without `--view`, the default camera of Isaac Lab looks at empty floor.

```bash
./isaaclab.sh -p scripts/reinforcement_learning/rsl_rl/play.py --task Isaac-UAV-SAR-Arena12-Direct-v0 \
    --agent rsl_rl_gru_dualclip_lamsched_cfg_entry_point --num_envs 1 --real-time --view follow \
    --checkpoint logs/rsl_rl/sar_arena12_gru_dualclip_lamsched/gru_dualclip_lamsched_s1/model_1499.pt
```

The pillars are the grey cylinders, and the victims are spheres that turn from red to amber while they are being
counted and to green when confirmed. When an episode ends (all victims found, a collision, leaving the area or an
empty battery), the layout changes and the UAV starts again, until the window is closed. For other policies, change
`--agent` and `--checkpoint` to the network and PPO version of the run folder. `play.py` may print a warning that the
policy export was skipped for some networks; this does not affect the flight.
`record_video.py` above writes annotated videos instead (flight path, enlarged UAV marker, area boundary).

The launchers of section [6](#6-everything-from-this-repository-only) test every policy of the article. They see
the Zenodo policies as trained and only run the tests. They skip every test whose result table already exists, so do
not unzip `figure_inputs.zip` into the same folder if you want to run the tests again. The main test of the 60
policies trained with standard PPO and DC-λ (46 conditions, about 16 hours on 2 GPUs) is

```bash
setsid nohup bash scripts/uav_research/run_limiter_retest.sh > run_limiter_retest.out 2>&1 < /dev/null &
```

It writes `logs/eval/test_main/`, one of the folders that `figure_inputs.zip` holds. Afterwards,
`unzip -n figure_inputs.zip` adds the other inputs of step 1 (the other test folders, the recorded episodes and the
Fig. 1 frame) and keeps your own results, since `-n` never overwrites a file. Step 1 then uses your own main test.

## 4. Training the policies (GPU)

Train one policy (network × PPO version × seed), for example the GRU with DC-λ and seed 1:

```bash
./isaaclab.sh -p scripts/reinforcement_learning/rsl_rl/train.py --task Isaac-UAV-SAR-Arena12-Direct-v0 \
    --agent rsl_rl_gru_dualclip_lamsched_cfg_entry_point --seed 1 --run_name gru_dualclip_lamsched_s1 --headless \
    agent.experiment_name=sar_arena12_gru_dualclip_lamsched
```

A run trains 4096 environments for 1500 iterations and saves a checkpoint every 50 iterations in
`logs/rsl_rl/sar_arena12_<network>_<version>/<date>_<time>_<network>_<version>_s<seed>/`. The folder and run names
above are the ones the test and figure scripts look for. The control tasks use their own names, for example
`sar_arena12privpos_mlp_ppo/<date>_<time>_mlp_ppo_privpos_s1/` (`fs120` and `estpos` likewise), which `run_grid.py`
and the launchers set. Training also writes Hydra's `outputs/` folder in the current folder and, in each run folder,
a `git/` folder with the state of the Isaac Lab checkout (rsl-rl does this). On one of our GPUs a run took about 2 hours for the MLP,
3.5 hours for the GRU and the LSTM, 7.5 hours for Mamba, 9 to 10.5 hours for GTrXL and 9.5 to 12 hours for xLSTM.

`scripts/uav_research/run_grid.py` sets these names for you, spreads several runs over several GPUs, continues an
interrupted run from its latest checkpoint and skips finished runs, for example the five seeds of one cell:

```bash
python scripts/uav_research/run_grid.py --tasks Isaac-UAV-SAR-Arena12-Direct-v0 --l2 gru --l1 dualclip_lamsched \
    --seeds 1 2 3 4 5 --gpus 0 1
```

The folders in `trained_policies.zip` are named without the date and time. Every script accepts both forms. Do not
mix your own runs and the Zenodo runs of the same cell in one folder, since the scripts would then find ten seeds.

## 5. Recorded episodes and videos (GPU)

These launchers need the trained policies (your own or `trained_policies.zip`). Each one can be stopped and started
again and skips finished work.

```bash
# recorded test episodes, maps, GIFs and Isaac Sim videos of 12 policies on all 46 conditions (about 7 h),
# then the controls B and C (4 policies) on the same layouts, which completes the 16 policies per condition
# (about 6 h); the episodes feed Fig. 6 and Figs. S12 to S14
bash scripts/uav_research/make_arena12_episodes_videos.sh logs/analysis/episodes_videos
bash scripts/uav_research/add_controls_episodes_videos.sh logs/analysis/episodes_videos
# Fig. 1 panel (a): Isaac Sim frame of one test episode with the Crazyflie drawn enlarged (about 10 min)
bash scripts/uav_research/run_fig1_isaac.sh logs/analysis/fig1_frame
```

The 12 grid policies of the episodes and videos are, in each cell, the seed closest to the cell median in our test.
They are set at the top of `make_arena12_episodes_videos.sh`, `add_controls_episodes_videos.sh` and
`make_training_videos.sh`. With your own training, choose the seeds closest to the median of your cells. The layouts
that are filmed and shown in Figs. 1, S12 to S14 are read from `layouts.txt`, which `plot_episodes.py` writes for each
condition.

**Videos of the policies during training.** No video was recorded during training itself.
`scripts/uav_research/make_training_videos.sh` replays checkpoints saved during training (iterations 0, 100, 250, 500,
1000 and 1499) of 12 policies, one per network and for standard PPO and DC-λ. The replays use the training mission
`t_easy01` without the altitude limit, in Isaac Sim with 16 environments. Every policy is filmed twice, once with the
mean action, as in testing, and once with actions sampled from the policy, as during training.

```bash
bash scripts/uav_research/make_training_videos.sh logs/analysis/training_videos
```

It needs the intermediate checkpoints, which your own training saves. With the Zenodo data, unzip
`trained_policies.zip` and `training_videos.zip` in the Isaac Lab folder. The second archive also holds the finished
videos, so the launcher skips every policy unless you pass a new output folder. `scripts/uav_research/record_video.py`
films any policy or checkpoint, and its `--stochastic` option samples the actions.

**Blender videos (optional).** `make_blender_videos.sh` exports two flights of the GRU trained with DC-λ (seed 1)
from Isaac Sim and renders them in Blender, once in a plain arena and once in a damaged warehouse. The people in these
videos only illustrate the victims, which are points in the simulation. It needs Blender 4.5 LTS and the free assets
described in `scripts/uav_research/fetch_blender_assets.py`, and takes about 9 hours on two GPUs.

```bash
python scripts/uav_research/fetch_blender_assets.py          # Poly Haven assets to ~/blender/assets/polyhaven
BLENDER=<path to blender> bash scripts/uav_research/make_blender_videos.sh
```

## 6. Everything from this repository only

Install Isaac Sim and Isaac Lab with this code (section [2](#2-installing-isaac-sim-and-isaac-lab-with-this-code-gpu)),
then run these launchers from the Isaac Lab folder, one after the other, each only when the one before has finished.
Steps 1 and 2 are the exception in how they run: `run_batch.sh` hands the work to a scheduler in the background and
returns after a few seconds. Request both, then wait until `bash scripts/uav_research/status.sh` shows that all 140
runs and their tests are done (one to two weeks on two GPUs) before step 3. Each launcher runs for hours or days, survives
closing the terminal when started as `setsid nohup bash <launcher> > <log> 2>&1 < /dev/null &`, can be started again
after an interruption, and skips finished work. They were written for our machine with two 20 GB GPUs and 32 GB RAM.
They run several jobs at once, wait for free memory before each start, and spread the jobs over the GPUs in `GPUS`.

| Step | Command | Trains | Tests and writes |
|---|---|---|---|
| 1 | `bash scripts/uav_research/run_batch.sh all` | 120 policies: 6 networks × 4 PPO versions × 5 seeds | 46 conditions without the altitude limit, `logs/eval/test_without_limit/testseed6/` |
| 2 | `bash scripts/uav_research/run_batch.sh controls` | 20 policies: noise floor (MLP, GRU, LSTM), noise cap (MLP) | the same, `testseed6_controls/` |
| 3 | `bash scripts/uav_research/run_limiter_retest.sh` | | main test with the altitude limit, 60 policies, `logs/eval/test_main/` |
| 4 | `bash scripts/uav_research/run_controls_abc.sh` | 20 policies: controls B and C | the remaining policies of steps 1 and 2 and B, C with the altitude limit, `logs/eval/test_main/` |
| 5 | `bash scripts/uav_research/run_controls_2.sh` | 25 policies: GTrXL noise floor, noise floor at the learning rate of standard PPO, frame-stacked MLP (D) | `logs/eval/test_controls_2/` |
| 6 | `bash scripts/uav_research/run_controls_3.sh` | 20 policies: estimator-fed MLP (E), xLSTM and Mamba noise floor | `logs/eval/test_controls_3/` |
| 7 | `bash scripts/uav_research/run_probe.sh` | | linear probe of the 60 policies of step 3, `logs/eval/test_controls_3/probe/` |
| 8 | `bash scripts/uav_research/run_controls_4.sh` | 10 policies: GRU given the estimate (GRU+E) | `logs/eval/test_controls_4/` |
| 9 | the three commands of section [5](#5-recorded-episodes-and-videos-gpu) | | recorded episodes, maps, videos and the Fig. 1 frame, `logs/analysis/` |
| 10 | `make_training_videos.sh`, `make_blender_videos.sh` (optional) | | videos, `logs/analysis/` |
| 11 | `bash scripts/uav_research/reproduce_arena12_paper.sh logs/analysis/paper_figures_check`, in the Python environment of section [1](#1-figures-and-numbers-of-the-article-cpu-only) (create it once; `install.sh` does not install these packages) | | all figures and numbers |

Steps 1 to 8 train all 215 policies of the article and every test. `run_batch.sh stop` stops steps 1 and 2, and
`bash scripts/uav_research/status.sh` shows their progress. The other launchers write their progress to a
`launcher*.log` in their output folder. Every test also writes one record per episode to `testseed6/episodes/`
(`test_per_episode.zip`). The step list at the top of `scripts/uav_research/reproduce_arena12_paper.sh` gives the
same order.

## Tasks

| Task id | Used in the article for |
|---|---|
| `Isaac-UAV-SAR-Arena12-Direct-v0` | the main study (all six networks) |
| `Isaac-UAV-SAR-Arena12-PrivPos-Direct-v0` | control C, MLP given the true position |
| `Isaac-UAV-SAR-Arena12-FS120-Direct-v0` | control D, MLP given the last 120 observations |
| `Isaac-UAV-SAR-Arena12-EstPos-Direct-v0` | control E and GRU+E, networks given the dead-reckoning position estimate |

Every task accepts every network and PPO version through `--agent rsl_rl_<network>_<version>_cfg_entry_point`.
The code also registers earlier tasks that the article does not use (`Isaac-UAV-SAR-Direct-v0`, the indoor
building and the random-battery pilot).

## Where things are

| Path | Contents |
|---|---|
| `source/isaaclab_tasks/isaaclab_tasks/direct/uav_sar/` | search-and-rescue environment and task registration |
| `source/isaaclab_tasks/isaaclab_tasks/direct/uav_sar/agents/rsl_rl_arena12_cfg.py` | training settings of the 12 m study |
| `source/isaaclab_tasks/isaaclab_tasks/direct/uav_rl_common/rsl_rl_grid_cfg.py` | shared PPO settings and network sizes of every cell |
| `scripts/reinforcement_learning/rsl_rl/algorithms/modular_ppo.py` | PPO with dual-clip and the λ schedule |
| `scripts/reinforcement_learning/rsl_rl/policies/` | GTrXL, xLSTM and Mamba actor-critics |
| `scripts/reinforcement_learning/rsl_rl/algorithms/packed_state_storage.py` | rollout storage for the GTrXL, xLSTM and Mamba states |
| `scripts/reinforcement_learning/rsl_rl/runners/modular_runner.py` | training loop |
| `scripts/reinforcement_learning/rsl_rl/train.py`, `play.py` | Isaac Lab's scripts, changed to use the runner above (`play.py` also has `--view arena` / `--view follow` for the viewer camera) |
| `scripts/uav_research/evaluate_sar.py`, `evaluate_conditions.py` | test script and the test conditions |
| `scripts/uav_research/make_arena12_figures.py`, `paper_numbers_arena12.py` | figures, tables and the numbers in the text |
| `scripts/uav_research/controls_numbers_*.py` | numbers of the control experiments |
| `scripts/uav_research/record_episodes.py`, `plot_episodes.py` | recorded test episodes and the episode maps |
| `scripts/uav_research/run_*.sh`, `make_*_videos.sh`, `run_batch.sh`, `scheduler.py`, `run_grid.py` | launchers of section 6 |
| `scripts/uav_research/launcher_env.sh` | shared setup of the launchers (Python environment, `GPUS`, memory limits) |
| `scripts/uav_research/reproduce_arena12_paper.sh` | figures and numbers, with the full step list at the top |

## Names used in the log folders

| In the files | In the article |
|---|---|
| `sar_arena12_<network>_<version>` | main study |
| `sar_arena12_mlpwide_*` | control B, parameter-matched MLP |
| `sar_arena12privpos_mlp_*` | control C, MLP given the true position |
| `sar_arena12fs120_mlp_*` | control D, MLP given the last 120 observations |
| `sar_arena12estpos_mlp_*` | control E, MLP given the dead-reckoning estimate |
| `sar_arena12estpos_gru_*` | GRU given the same estimate (GRU+E) |
| `*_ppo_floor05` | noise floor (minimum action noise 0.5) under standard PPO |
| `*_ppo_floor05_lrreplay` | noise floor at the learning rate of standard PPO |
| `sar_arena12_mlp_dualclip_lamsched_cap1` | noise cap (maximum action noise 1.0) |

## Questions and problems

Please open an issue on this GitHub repository.

## License

BSD-3-Clause (`LICENSE`), the license of Isaac Lab. The copyright of the code written for this paper is held by its
authors, that of Isaac Lab by the Isaac Lab Project Developers. `train.py` and `play.py` are modified Isaac Lab files.

## Citation

[Citation of the article, to be added after publication.] Please also cite Isaac Lab.
