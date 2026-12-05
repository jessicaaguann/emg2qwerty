# C147/247 Final Project
### Fall 2026 

This course project is built upon the emg2qwerty work from Meta. The first section of this README provides some guidance for working with the repo and contains a running list of FAQs. **Note that the rest of the README is from the original repo and we encourage you to take a look at their work.**

## Guiding Tips + FAQs
_Last updated 2/13/2025_
- Read through the Project Guidelines to ensure that you have a clear understanding of what we expect
- Familiarize yourself with the prediction task and get a high-level understanding of their base architecture (it would be beneficial to read about CTC loss)
- Get comfortable with the codebase
  - ```lightning.py``` + ```modules.py``` - where most of your model architecture development will take place
  - ```data.py``` - defines PyTorch dataset (likely will not need to touch this much)
  - ```transforms.py``` - implement more data transforms and other preprocessing techniques
  - ```config/*.yaml``` - modify model hyperparameters and PyTorch Lightning training configuration
    - **Q: How do we update these configuration files?** A: Note the structure of YAML files include basic key-value pairs (i.e. ```<key>: <value>```) and hierarchical structure. So, for instance, if we wanted to update the ```mlp_features``` hyperparameter of the ```TDSConvCTCModule```, we would change the value at line 5 of ```config/model/tds_conv_ctc.yaml``` (under ```module```). _Read more details [here](https://pytorch-lightning.readthedocs.io/en/1.3.8/common/lightning_cli.html)._
    - **Q: Where do we configure data splitting?** A: Refer to ```config/user/single_user.yaml```. Be careful with your edits, so that you don't accidentally move the test data into your training set.

# emg2qwerty
[ [`Paper`](https://arxiv.org/abs/2410.20081) ] [ [`Dataset`](https://fb-ctrl-oss.s3.amazonaws.com/emg2qwerty/emg2qwerty-data-2021-08.tar.gz) ] [ [`Blog`](https://ai.meta.com/blog/open-sourcing-surface-electromyography-datasets-neurips-2024/) ] [ [`BibTeX`](#citing-emg2qwerty) ]

A dataset of surface electromyography (sEMG) recordings while touch typing on a QWERTY keyboard with ground-truth, benchmarks and baselines.

<p align="center">
  <img src="https://github.com/user-attachments/assets/71a9f361-7685-4188-83c3-099a009b6b81" height="80%" width="80%" alt="alt="sEMG recording" >
</p>

## Setup

```shell
# Install [git-lfs](https://git-lfs.github.com/) (for pretrained checkpoints)
git lfs install

# Clone the repo, setup environment, and install local package
git clone git@github.com:joe-lin-tech/emg2qwerty.git ~/emg2qwerty 
cd ~/emg2qwerty
conda env create -f environment.yml
conda activate emg2qwerty
pip install -e .

# Download the dataset, extract, and symlink to ~/emg2qwerty/data
cd ~ && wget https://fb-ctrl-oss.s3.amazonaws.com/emg2qwerty/emg2qwerty-data-2021-08.tar.gz
tar -xvzf emg2qwerty-data-2021-08.tar.gz
ln -s ~/emg2qwerty-data-2021-08 ~/emg2qwerty/data
```

## Data

The dataset consists of 1,136 files in total - 1,135 session files spanning 108 users and 346 hours of recording, and one `metadata.csv` file. Each session file is in a simple HDF5 format and includes the left and right sEMG signal data, prompted text, keylogger ground-truth, and their corresponding timestamps. `emg2qwerty.data.EMGSessionData` offers a programmatic read-only interface into the HDF5 session files.

To load the `metadata.csv` file and print dataset statistics,

```shell
python scripts/print_dataset_stats.py
```

<p align="center">
  <img src="https://user-images.githubusercontent.com/172884/131012947-66cab4c4-963c-4f1a-af12-47fea1681f09.png" alt="Dataset statistics" height="50%" width="50%">
</p>

To re-generate data splits,

```shell
python scripts/generate_splits.py
```

The following figure visualizes the dataset splits for training, validation and testing of generic and personalized user models. Refer to the paper for details of the benchmark setup and data splits.

<p align="center">
  <img src="https://user-images.githubusercontent.com/172884/131012465-504eccbf-8eac-4432-b8aa-0e453ad85b49.png" alt="Data splits">
</p>

To re-format data in [EEG BIDS format](https://bids-specification.readthedocs.io/en/stable/04-modality-specific-files/03-electroencephalography.html),

```shell
python scripts/convert_to_bids.py
```

## Training

Generic user model:

```shell
python -m emg2qwerty.train \
  user=generic \
  trainer.accelerator=gpu trainer.devices=8 \
  --multirun
```

Personalized user models:

```shell
python -m emg2qwerty.train \
  user="single_user" \
  trainer.accelerator=gpu trainer.devices=1
```

If you are using a Slurm cluster, include "cluster=slurm" override in the argument list of above commands to pick up `config/cluster/slurm.yaml`. This overrides the Hydra Launcher to use [Submitit plugin](https://hydra.cc/docs/plugins/submitit_launcher). Refer to Hydra documentation for the list of available launcher plugins if you are not using a Slurm cluster.

## Testing

Greedy decoding:

```shell
python -m emg2qwerty.train \
  user="glob(user*)" \
  checkpoint="${HOME}/emg2qwerty/models/personalized-finetuned/\${user}.ckpt" \
  train=False trainer.accelerator=cpu \
  decoder=ctc_greedy \
  hydra.launcher.mem_gb=64 \
  --multirun
```

Beam-search decoding with 6-gram character-level language model:

```shell
python -m emg2qwerty.train \
  user="glob(user*)" \
  checkpoint="${HOME}/emg2qwerty/models/personalized-finetuned/\${user}.ckpt" \
  train=False trainer.accelerator=cpu \
  decoder=ctc_beam \
  hydra.launcher.mem_gb=64 \
  --multirun
```

The 6-gram character-level language model, used by the first-pass beam-search decoder above, is generated from [WikiText-103 raw dataset](https://huggingface.co/datasets/wikitext), and built using [KenLM](https://github.com/kpu/kenlm). The LM is available under `models/lm/`, both in the binary format, and the human-readable [ARPA format](https://cmusphinx.github.io/wiki/arpaformat/). These can be regenerated as follows:

1. Build kenlm from source: <https://github.com/kpu/kenlm#compiling>
2. Run `./scripts/lm/build_char_lm.sh <ngram_order>`

## License

emg2qwerty is CC-BY-NC-4.0 licensed, as found in the LICENSE file.

## Citing emg2qwerty

```
@misc{sivakumar2024emg2qwertylargedatasetbaselines,
      title={emg2qwerty: A Large Dataset with Baselines for Touch Typing using Surface Electromyography},
      author={Viswanath Sivakumar and Jeffrey Seely and Alan Du and Sean R Bittner and Adam Berenzweig and Anuoluwapo Bolarinwa and Alexandre Gramfort and Michael I Mandel},
      year={2024},
      eprint={2410.20081},
      archivePrefix={arXiv},
      primaryClass={cs.LG},
      url={https://arxiv.org/abs/2410.20081},
}
```
## Part (a): Architecture Comparison (Subject `#89335547`)

All models were trained for **40 epochs** (`max_epochs=40`, `batch_size=32`, `lr=0.001`, `seed=1501`) on Subject `#89335547` (`user=single_user`: 16 train / 1 val / 1 test session) using greedy CTC decoding (`CTCGreedyDecoder`):

| Architecture | Model Config | Params | Val CER (%) | Test CER (%) | Test SER (%) | Test DER (%) | Test IER (%) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **TDS ConvNet** | `model=tds_conv_ctc` | ~3.0M | 25.49 | **25.01** | 16.51 | 2.66 | 5.83 |
| **Bi-LSTM** | `model=lstm_ctc` (`bidirectional=True`) | 3.1M | 26.67 | **25.63** | 16.71 | 2.03 | 6.89 |
| **Bi-GRU** | `model=gru_ctc` (`bidirectional=True`) | ~2.3M | 26.67 | **25.87** | 16.77 | 3.31 | 5.79 |
| **Uni-LSTM** | `model=lstm_ctc` (`bidirectional=False`) | ~1.6M | 37.80 | **35.81** | 18.67 | 2.91 | 14.22 |

### Reproduction Commands
- **TDS ConvNet:** `PYTHONPATH=. python -m emg2qwerty.train user=single_user model=tds_conv_ctc trainer.max_epochs=40 trainer.accelerator=gpu trainer.devices=1`
- **Bi-LSTM:** `PYTHONPATH=. python -m emg2qwerty.train user=single_user model=lstm_ctc model.module.bidirectional=True trainer.max_epochs=40 trainer.accelerator=gpu trainer.devices=1`
- **Uni-LSTM:** `PYTHONPATH=. python -m emg2qwerty.train user=single_user model=lstm_ctc model.module.bidirectional=False trainer.max_epochs=40 trainer.accelerator=gpu trainer.devices=1`
- **Bi-GRU:** `PYTHONPATH=. python -m emg2qwerty.train user=single_user model=gru_ctc model.module.bidirectional=True trainer.max_epochs=40 trainer.accelerator=gpu trainer.devices=1`

## Part (b): Preprocessing & Data Augmentation Ablations (TDS ConvNet, 40 Epochs)

To investigate how input representations and invariances affect personalized sEMG-to-QWERTY decoding, we systematically ablated spectral spatial filtering, circumferential wristband channel rotation, SpecAugment time/frequency masking, and temporal alignment jitter (`±60 ms`) on Subject `#89335547` using the TDS ConvNet backbone for 40 epochs.

| Augmentation Config | Active Transforms (`train`) | Val CER (%) | Test CER (%) | Test SER (%) | Test DER (%) | Test IER (%) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **`spatial_filter`** | Discrete Laplacian wrist spatial filter (no aug) | 27.36 | 31.86 | 14.48 | 1.53 | 15.84 |
| **`no_aug`** | Raw log-spectrograms only (`n_fft=64`, `hop=16`) | 26.16 | 29.54 | 15.45 | 2.49 | 11.61 |
| **`strong_aug`** | Spatial shift `±2` + heavy SpecAugment | 26.52 | 28.77 | 18.59 | 1.90 | 8.28 |
| **`specaug_only`** | SpecAugment time/frequency masking only | 26.78 | 28.72 | 16.30 | 2.16 | 10.27 |
| **`strong_band_rot_only`** | Spatial band rotation `±2` only | 23.04 | 25.65 | 17.14 | 2.33 | 6.18 |
| **`band_rot_only`** | Spatial band rotation `±1` only | 22.44 | 25.14 | 15.09 | 2.25 | 7.80 |
| **`default` (`log_spectrogram`)** | Spatial shift `±1` + default SpecAugment (Part a baseline) | — | 25.01 | — | — | — |
| **`jitter_only`** | Temporal alignment jitter (`±60 ms`) only | 20.29 | 23.47 | 13.49 | 1.66 | 8.32 |
| **`jitter_band_rot` (Best)** | **Temporal jitter (`±60 ms`) + Band rotation (`±1`)** | **19.49** | **21.24** | **13.75** | **1.71** | **5.79** |

### Reproduction Commands
```bash
# 1. Discrete Laplacian spatial filter (no augmentation)
PYTHONPATH=. python -m emg2qwerty.train user=single_user model=tds_conv_ctc transforms=spatial_filter trainer.max_epochs=40 trainer.accelerator=gpu trainer.devices=1

# 2. Unaugmented baseline (raw log-spectrograms)
PYTHONPATH=. python -m emg2qwerty.train user=single_user model=tds_conv_ctc transforms=no_aug trainer.max_epochs=40 trainer.accelerator=gpu trainer.devices=1

# 3. Strong augmentation (spatial shift ±2 + heavy SpecAugment)
PYTHONPATH=. python -m emg2qwerty.train user=single_user model=tds_conv_ctc transforms=strong_aug trainer.max_epochs=40 trainer.accelerator=gpu trainer.devices=1

# 4. SpecAugment only
PYTHONPATH=. python -m emg2qwerty.train user=single_user model=tds_conv_ctc transforms=specaug_only trainer.max_epochs=40 trainer.accelerator=gpu trainer.devices=1

# 5. Strong band rotation (±2) only
PYTHONPATH=. python -m emg2qwerty.train user=single_user model=tds_conv_ctc transforms=strong_band_rot_only trainer.max_epochs=40 trainer.accelerator=gpu trainer.devices=1

# 6. Band rotation (±1) only
PYTHONPATH=. python -m emg2qwerty.train user=single_user model=tds_conv_ctc transforms=band_rot_only trainer.max_epochs=40 trainer.accelerator=gpu trainer.devices=1

# 7. Default baseline (spatial shift ±1 + SpecAugment)
PYTHONPATH=. python -m emg2qwerty.train user=single_user model=tds_conv_ctc trainer.max_epochs=40 trainer.accelerator=gpu trainer.devices=1

# 8. Temporal alignment jitter (±60 ms) only
PYTHONPATH=. python -m emg2qwerty.train user=single_user model=tds_conv_ctc transforms=jitter_only trainer.max_epochs=40 trainer.accelerator=gpu trainer.devices=1

# 9. Best combined configuration: Temporal jitter (±60 ms) + Band rotation (±1)
PYTHONPATH=. python -m emg2qwerty.train user=single_user model=tds_conv_ctc transforms=jitter_band_rot trainer.max_epochs=40 trainer.accelerator=gpu trainer.devices=1
```
