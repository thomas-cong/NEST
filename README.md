# NEST: EEG + structural MRI to fMRI

Official code for [NEST: A Large-Scale Benchmark for Predicting fMRI in Native Anatomy from EEG and Structural MRI](https://arxiv.org/pdf/2612.18127v1).


<p align="center">
  <img align="middle" src="./assets/overview.png" alt="overview"/>
</p>


NEST predicts 120-frame fMRI sequences from EEG and a subject's structural MRI. It
regresses frozen [MAISI](https://github.com/NVIDIA-Medtech/NV-Generate-CTMR) latents of
the BOLD volumes from frozen [REVE](https://huggingface.co/brain-bzh/reve-base) EEG
features, conditioned on the MAISI latent of the T1w scan. Data come from the Healthy
Brain Network movie scans (*Despicable Me*, *The Present*). EEG and fMRI were recorded in
separate sessions and aligned by movie time, so this is movie-transfer prediction, not
simultaneous EEG–fMRI reconstruction.

## Installation

Python 3.11 with a CUDA GPU (tested with PyTorch 2.6.0, CUDA 12.4):

```bash
pip install -r requirements.txt
```

Evaluation decodes with the [MAISI autoencoder](https://huggingface.co/nvidia/NV-Generate-CT)
(`models/autoencoder_v1.pt`); pass it with `--maisi` or set `NEST_MAISI_CKPT`.

## Data

Download the preprocessed features from the Hugging Face dataset
[`tcong13/NEST`](https://huggingface.co/datasets/tcong13/NEST) into `DATA`:

```text
DATA/
  movieDM/latents.zarr     MAISI latents of the T1w and every BOLD frame
  movieTP/latents.zarr
  atlas/<subject>.npy      DiFuMo-64 pooled onto the latent grid (training loss)
  eeg/{DespicableMe,ThePresent}/<subject>.npy   200-Hz movie EEG, 129 channels
  roi/                     measured DiFuMo-64 time series and FD
```

Subjects and TRAIN/VAL/TEST splits are fixed in `configs/{dm,tp}_cohort.json`
(DM 787/40/77, TP 841/40/83).

### Preprocessing from raw HBN

Evaluation and the baselines also need the measured fMRI volumes (`DATA/paired/`), which
are not redistributed. To rebuild them, or everything above, download the raw data and
run each subject through fMRIPrep 25.2.3, our filtering (`prepare.py`) and MAISI encoding
(`encode.py`):

```bash
bash preprocessing/download.sh hbn
export HBN=hbn OUT=DATA FMRIPREP_SIF=fmriprep-25.2.3.sif FS_LICENSE=license.txt NEST_MAISI_CKPT=autoencoder_v1.pt
sbatch --array=1-998 preprocessing/run.sh        # or: bash preprocessing/run.sh sub-NDARAA306NT2
```

fMRIPrep runs in T1w space without FreeSurfer. We then high-pass the BOLD (linear detrend
and 0.008 Hz), resample it to a 72×88×72, 2.4-mm box centred on the brain, and crop and
filter the EEG to the movie (common average reference, 0.3-Hz high-pass, 60-Hz notch,
200 Hz).

## Training

```bash
python train.py --task movieDM --data DATA --output runs/nest_dm
```

Use `--task movieTP` for *The Present*. Training runs 20 epochs
and saves `model_epoch_N.pth` after each; rerunning the command resumes. `--check`
verifies the data on CPU and exits.

## Evaluation

Pick the epoch with the best VAL ROI correlation, then score it once on TEST:

```bash
python evaluate.py --task movieDM --split val --checkpoint runs/nest_dm/best_epoch.pth --data DATA
python evaluate.py --task movieDM --split test --checkpoint runs/nest_dm/best_epoch.pth --data DATA
```

Each subject's whole sequence is predicted in overlapping windows, decoded and compared
to the measured fMRI: ROI temporal correlation, FC edge correlation/RMSE, and voxel MSE,
PSNR and SSIM inside the DiFuMo mask, averaged over all subjects and over subjects with
mean FD < 0.2 mm. Results go to `runs/nest_dm/best_epoch/report.json`. Add
`--shards N --shard I` to split subjects over several GPU jobs.

## Pretrained weights

`weights/{movieDM,movieTP}/` holds the VAL-selected NEST and baseline weights. Evaluate them directly:

```bash
python evaluate.py --task movieDM --split test --checkpoint weights/movieDM/nestor.pt --data DATA
```

## Baselines

[UnEBOLT](https://github.com/neurdylab/UnEBOLT) and [E2fNet](https://github.com/kgr20/E2fNet)
run from their released code, predicting each frame from the 16 s of EEG before it:

```bash
pip install -r requirements-baselines.txt   # separate environment
git clone https://github.com/neurdylab/UnEBOLT external/UnEBOLT && git -C external/UnEBOLT checkout 09a3828
git clone https://github.com/kgr20/E2fNet external/E2fNet && git -C external/E2fNet checkout 867704c

python baselines/prepare.py --data DATA --labram labram-base.pth
python baselines/train_unebolt.py --task movieDM
python baselines/train_e2fnet.py --task movieDM
python baselines/evaluate.py --model unebolt --task movieDM
python baselines/evaluate.py --model e2fnet --task movieDM
```

`labram-base.pth` is the official [LaBraM](https://github.com/935963004/LaBraM) checkpoint.
Outputs go to `runs/baselines/`.

## Acknowledgements

Data: [Healthy Brain Network](https://fcon_1000.projects.nitrc.org/indi/cmi_healthy_brain_network/)
and HBN-EEG (see the [dataset card](release/DATASET_CARD.md) for license and
citations). Models: MAISI, REVE, UnEBOLT, E2fNet and LaBraM, linked above.


## Citation
If you use this code for your research, please cite our paper.


```
@article{cong2026nest,
  title={NEST: A Large-Scale Benchmark for Predicting fMRI in Native Anatomy from EEG and Structural MRI},
  author={Cong, Thomas and Yu, Xinkai and Kontras, Konstantinos and Dai, Wei and De Vos, Maarten and Liang, Paul Pu and Fiete, Ila and Hwang, Jaedong},
  journal={arXiv preprint arXiv:2612.18127},
  year={2026}
}
```
