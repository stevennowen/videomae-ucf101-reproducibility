# Reproducing VideoMAE on UCF101

IF5152 reproducibility project, track V2 (Video Transformers).

The target paper is Tong et al., [VideoMAE](https://arxiv.org/abs/2203.12602) (NeurIPS 2022). Full pre-training is out of reach on a single GPU, so this project evaluates the released checkpoints, measures why pre-training does not fit, and runs a small surrogate instead.

## Experiments

| Experiment | What it answers |
| --- | --- |
| Linear heads on two VideoMAE checkpoints vs. zero-shot CLIP, 10 classes | Where does a video model help, motion or appearance? |
| Shuffled and single-frame test clips | Do the models really use frame order? |
| The same models on all 101 classes | How far is this setup from the paper? |
| Timed pre-training steps with 8, 16 and 32 frames | Why can pre-training not be replicated? |
| Short pre-training from random weights | What does a scaled-down version give? |

## Layout

```
notebooks/videomae_ucf101.ipynb   runs everything
src/                              download, data, models, probing, pre-training, plots and PDF
results/                          tables and figures written by the notebook
report.pdf                        the report, built from report.md
```

## Requirements

An NVIDIA GPU, about 20 GB of free disk and an internet connection for the first run. The settings in `src/config.py` target an 8 GB laptop GPU on Windows.

```powershell
pip install torch==2.13.0 --index-url https://download.pytorch.org/whl/cu130
```

```powershell
pip install -r requirements.txt jupyter
```

## Run

Open `notebooks/videomae_ucf101.ipynb` in VS Code or Jupyter.

1. Set `SMOKE_TEST = True` and run all cells. This checks the whole pipeline on a few videos.
2. Set `SMOKE_TEST = False`, restart the kernel and run all cells again.
3. Save the notebook with its outputs.

To run it from the terminal instead, use this command. Cell outputs are saved into the notebook.

```powershell
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 notebooks/videomae_ucf101.ipynb
```

The first run downloads UCF101 and the official split lists into `data/`, and the model weights from Hugging Face. If the UCF101 download fails, save `UCF101.rar` and `UCF101TrainTestSplits-RecognitionTask.zip` from the [dataset page](https://www.crcv.ucf.edu/data/UCF101.php) into `data/` with a browser and run again.

Keep the laptop plugged in, turn off sleep and close other heavy programs. Features are cached in `cache/`, so an interrupted run does not repeat finished extraction. Delete `cache/` after changing the preprocessing code.

Set `RUN_FULL_UCF101 = False` to skip the 101-class comparison, which is the slowest part. If the GPU runs out of memory, lower `batch_size` or `surrogate_batch_size` in `src/config.py`.

## Report

After editing `report.md`, rebuild the PDF from the project folder.

```powershell
python -m src.report
```

## Reproducibility

All random seeds are fixed (42 for the run, 0 to 2 for the linear heads). Settings live in `src/config.py`. Every run writes the hardware and library versions to `results/environment.json`.
