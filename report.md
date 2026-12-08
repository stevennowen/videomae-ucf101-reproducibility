# Reproducing VideoMAE on UCF101
# with a Single Laptop GPU

Reproducibility Project, IF5152 Deep Learning for Computer Vision
Track V2, Video Transformers
13523103

## 1. Paper Claim Summary

VideoMAE (Tong et al., NeurIPS 2022) pre-trains a video transformer without labels. It hides about 90% of the space-time cubes of a clip, using the same spatial positions in every frame, which the authors call tube masking. The encoder reads only the visible cubes and a light decoder predicts the pixels of the hidden ones. After pre-training the decoder is thrown away and the encoder is fine-tuned for classification.

This project targets the transfer result in Table 4 of the paper. A 16-frame ViT-B is pre-trained on Kinetics-400 without labels, fine-tuned on UCF101 and reaches 96.1% top-1 accuracy. Table 1 lists it next to the other numbers used for comparison here.

| Setting in the paper | Top-1 (%) | Source |
| --- | --- | --- |
| Kinetics-400 pre-training, fine-tuned on UCF101 | **96.1** | Table 4 |
| UCF101 pre-training and fine-tuning | 91.3 | Table 2 |
| UCF101 supervised training from scratch | 51.4 | Table 2 |
| Something-Something V2, fine-tuning | 69.6 | Table 3 |
| Something-Something V2, linear probing | 38.9 | Table 3 |

*Table 1. Reference results from the paper, all with a 16-frame ViT-B.*

| Item | Setup reported by the paper |
| --- | --- |
| Hardware | 64 GPUs for Kinetics-400 and 8 GPUs for UCF101. Table 3 times pre-training on 64 Tesla V100 |
| Datasets | Kinetics-400 with about 240k training videos, UCF101 with about 9.5k |
| Input | 16 frames with temporal stride 4 at 224 × 224 |
| Kinetics-400 pre-training | 90% masking, AdamW, base learning rate 1.5e-4, weight decay 0.05, batch 1024, 800 epochs, 40 warmup epochs, cosine decay |
| UCF101 pre-training | 75% masking, base learning rate 3e-4, batch 192, 3200 epochs |
| UCF101 fine-tuning | 100 epochs, batch 128, base learning rate 5e-4, layer decay 0.7, drop path 0.2, repeated augmentation |
| Testing | 5 clips with 3 crops each |

*Table 2. Hardware, data and hyperparameters of the paper. The learning rate is scaled by batch size / 256.*

## 2. Environment and Implementation Gap Analysis

All experiments ran on a Windows 11 laptop with an NVIDIA GeForce RTX 5050 Laptop GPU with 8 GB of memory, Python 3.11.9, PyTorch 2.13.0 with CUDA 13.0 and transformers 5.17.0. The CUDA toolkit on the machine reports nvcc 13.2. Nothing is compiled from source, so the version difference has no effect. UCF101 is a 6.9 GB archive and the disk had 94 GB free. The track assumes 16 GB of GPU memory, twice what this card has, so features were extracted in batches of 4. With the data in place the whole notebook finishes in under an hour.

Three released models were evaluated. VideoMAE SSL starts from the same kind of weights as the 96.1% result. VideoMAE K400 has also seen the Kinetics-400 action labels, which that result does not use.

| Name in this report | Hugging Face checkpoint | Training before this project |
| --- | --- | --- |
| VideoMAE SSL | MCG-NJU/videomae-base | Kinetics-400 without labels, 1600 epochs |
| VideoMAE K400 | MCG-NJU/videomae-base-finetuned-kinetics | The same, then fine-tuned with Kinetics-400 labels |
| CLIP zero-shot | openai/clip-vit-base-patch16 | Image and text pairs |

*Table 3. The three pretrained models.*

| Aspect | Paper | This work |
| --- | --- | --- |
| Trained part | The whole network | A linear head on frozen features |
| Test views per video | 15 | 1 centre clip |
| Augmentation | Strong, with repeated augmentation | None |
| Classifier training | 100 epochs of fine-tuning | AdamW, learning rate 1e-3, weight decay 0.05, batch 64, 50 epochs, 3 seeds |

*Table 4. Where the evaluation differs from the paper.*

Each frame is resized so that its short side is 224 pixels and then centre cropped. The clip takes 16 frames at stride 4 from the middle of the video, and short videos repeat their last frame. The linear head reads the mean of all output tokens, standardised with training statistics. CLIP receives the same 16 frames, averages their embeddings and compares the result with text prompts such as "a video of playing guitar." Training and testing follow official split 1, with 9,537 training and 3,783 test videos. All seeds are fixed, 42 for the run and 0 to 2 for the heads.

Setting up the experiments exposed three practical gaps.

- **Attention bias names.** The released checkpoints store the attention biases as `q_bias` and `v_bias`, while the VideoMAE layers in transformers 5.17.0 look for `query.bias` and `value.bias`. A plain `from_pretrained` call only prints a loading report and leaves the biases unloaded. Our loader copies the 24 biases of each checkpoint to the new names, sets the unused key bias to zero and stops on any other mismatch.
- **Memory behaviour on Windows.** When the GPU is full, the Windows driver moves data into system memory and training slows down instead of failing. The benchmark caps PyTorch at 95% of the GPU memory so that a batch that does not fit is recorded as out of memory.
- **Transfer recipe.** The appendix lists fine-tuning settings per dataset. We did not find a separate recipe for the transfer from Kinetics-400 to UCF101.

## 3. Replication Results and Root-Cause Analysis

| Setting | Labels used before UCF101 | Trained on UCF101 | Views | Top-1 (%) |
| --- | --- | --- | --- | --- |
| Paper, Table 4 | None | Whole network | 15 | 96.1 |
| Paper, Table 2 | None | Whole network | 15 | 91.3 |
| Ours, VideoMAE SSL | None | Linear head | 1 | 72.98 |
| Ours, VideoMAE K400 | Kinetics-400 | Linear head | 1 | 96.88 |
| Ours, CLIP zero-shot | Image captions | Nothing | 1 | 70.37 |

*Table 5. Paper against this work on all 101 classes of UCF101. Linear head rows average three seeds on split 1.*

The 96.1% result was not reproduced. VideoMAE SSL is the closest starting point and reaches 72.98%, which is 23.1 points lower. Three differences separate the two numbers. The backbone is frozen, each video gives one view instead of 15, and there is no augmentation. The frozen backbone is likely the largest of them. The paper's own Table 3 shows linear probing at 38.9% against 69.6% for fine-tuning on Something-Something V2, a drop of 30.7 points from the same pre-trained weights. The track asks for head fine-tuning, so the whole network was not updated.

VideoMAE K400 scores 96.88%, above the paper number, although it follows a different recipe. It was already trained with Kinetics-400 labels, and classes such as squat, lunge, skipping rope, tai chi and playing guitar exist in both datasets. A linear head only has to map features that already separate similar actions. The 23.9 points between our two VideoMAE rows show what that supervised stage adds when the backbone cannot change.

**Why pre-training was not replicated.** We timed real training steps of a randomly initialised ViT-B VideoMAE with 90% tube masking. Table 6 and Figure 1 give the results.

| Frames | Visible tokens | Largest batch that fits | Videos per second | Peak VRAM at batch 8 (GB) |
| --- | --- | --- | --- | --- |
| 8 | 80 | 32 | 105.8 | 3.15 |
| 16 | 160 | 16 | 46.6 | 4.03 |
| 32 | 320 | 8 | 16.8 | 5.82 |

*Table 6. Cost of pre-training steps on the 8 GB GPU. Throughput is measured at the largest batch that fits.*

![](results/pretraining_benchmark.png)

*Figure 1. (a) Training throughput and (b) peak memory against batch size. Missing points ran out of memory.*

| Schedule | Training videos | Epochs | Days on this GPU |
| --- | --- | --- | --- |
| Kinetics-400, paper default | 240,000 | 800 | 47.7 |
| Kinetics-400, released checkpoint | 240,000 | 1600 | 95.3 |
| UCF101 only | 9,537 | 3200 | 7.6 |

*Table 7. Projected training time at 46.6 videos per second.*

**Time is the binding limit.** The released checkpoint would need more than three months of uninterrupted training on this laptop. These figures are lower bounds, since they leave out video decoding and the UCF101 recipe masks only 75%, which is slower. The paper gives a similar picture. Pre-training for 800 epochs on Something-Something V2 took 19.5 hours on 64 V100 GPUs, about 1,250 GPU hours. Scaled to the 240k videos of Kinetics-400 this is about 1,770 GPU hours, or 74 days on one V100.

**Memory.** The paper uses a batch of 1024 and this GPU holds 16 clips of 16 frames. Peak memory follows batch size times frames. A batch of 32 at 8 frames, 16 at 16 frames and 8 at 32 frames all peak at 5.82 GB. Memory therefore grew linearly with clip length here, because the model runs on PyTorch scaled dot product attention, which does not need to store the full attention matrix. The quadratic cost of attention appears in time. With the same number of frames per batch, throughput falls from 846 to 537 frames per second as clips grow from 8 to 32 frames.

During feature extraction the GPU waited 11 ms per clip for decoded video, while a forward pass took 29 ms for VideoMAE and 42 ms for CLIP. Decoding did not hold back the evaluation.

**Surrogate experiment.** As a scaled-down version of the paper, a ViT-B was pre-trained from random weights on the 926 training videos of the 10-class subset described in Section 4. It ran for 20 epochs with 75% masking, batch 8 and a scaled learning rate of 9.4e-6. The same linear probe then scored it against random weights and the released checkpoint.

| Encoder | Top-1 (%) | Motion (%) | Appearance (%) |
| --- | --- | --- | --- |
| Random weights | 47.81 ± 1.95 | 24.66 | 70.42 |
| Surrogate, 20 epochs | 48.74 ± 3.59 | 24.68 | 72.32 |
| VideoMAE SSL | 87.11 ± 0.40 | 78.55 | 96.43 |

*Table 8. Linear probe on the 10-class subset, mean of three seeds.*

![](results/head_loss.png) ![](results/surrogate_loss.png)

*Figure 2. Loss curves of the linear heads on the left and of the surrogate pre-training on the right.*

The surrogate gains 0.9 points over random weights, less than the spread between seeds. Its reconstruction loss fell from 1.086 to 0.934. The targets are normalised inside each cube, so predicting the mean colour of every cube already scores close to 1, and the model barely moved past that. The size of the run explains it. It saw 18,520 clips in 2,320 optimiser steps. The paper's UCF101 schedule is about 30.5 million clips and 159,000 steps, and the released Kinetics-400 checkpoint saw about 20,000 times more clips than our surrogate.

## 4. Diagnostic and Ablation Study

The track asks for zero-shot CLIP with temporal pooling against fine-tuned VideoMAE on motion-heavy and appearance-heavy classes. The subset has 926 training and 357 test videos in two groups of five classes.

| Group | Classes |
| --- | --- |
| Motion | BodyWeightSquats, Lunges, JumpingJack, JumpRope, TaiChi |
| Appearance | PlayingGuitar, PlayingPiano, Billiards, Surfing, Typing |

*Table 9. The two class groups.*

To check that the groups really differ in their use of time, every model was also tested on shuffled frames and on the middle frame repeated 16 times. Heads were trained on ordered clips only. CLIP stays zero-shot, so it uses no UCF101 labels while the VideoMAE heads do. It averages frame embeddings, which means shuffling cannot change its output and also serves as a check of the pipeline.

| Model | Test clips | Top-1 (%) | Motion (%) | Appearance (%) |
| --- | --- | --- | --- | --- |
| VideoMAE K400 | ordered | **98.88** | **97.60** | **100.00** |
| VideoMAE K400 | shuffled | 97.95 | 95.38 | 100.00 |
| VideoMAE K400 | single frame | 80.58 | 59.45 | 100.00 |
| VideoMAE SSL | ordered | 87.11 | 78.55 | 96.43 |
| VideoMAE SSL | shuffled | 68.91 | 46.24 | 89.48 |
| VideoMAE SSL | single frame | 57.52 | 41.06 | 73.33 |
| CLIP zero-shot | ordered | 78.15 | 54.52 | **100.00** |
| CLIP zero-shot | shuffled | 78.15 | 54.52 | 100.00 |
| CLIP zero-shot | single frame | 77.31 | 53.50 | 100.00 |

*Table 10. Ablation results. Group columns are mean class accuracy and the standard deviation over three seeds stays below 3 points.*

![](results/group_accuracy.png)

*Figure 3. Accuracy by class group and frame order.*

**Appearance classes.** CLIP and VideoMAE K400 both reach 100%, and CLIP still does with a single frame. A guitar, a billiard table or a wave is enough to name the action, so a video model adds nothing here.

**Motion classes.** VideoMAE K400 reaches 97.60%, VideoMAE SSL 78.55% and CLIP 54.52%. Table 11 shows that CLIP almost never recognises JumpingJack or BodyWeightSquats, and Figure 4 shows that the largest share of both goes to Lunges. TaiChi is the exception with 100%, which suggests that its setting and posture are recognisable from still images.

| Motion class | CLIP zero-shot | VideoMAE K400 | VideoMAE SSL |
| --- | --- | --- | --- |
| BodyWeightSquats | 10.00 | 96.67 | 78.89 |
| Lunges | 72.97 | 95.50 | 80.18 |
| JumpingJack | 5.41 | 98.20 | 93.69 |
| JumpRope | 84.21 | 100.00 | 44.74 |
| TaiChi | 100.00 | 97.62 | 95.24 |

*Table 11. Accuracy in percent on each motion class with ordered clips.*

**Role of time.** Shuffling costs VideoMAE SSL 32.3 points on motion classes and 7.0 on appearance classes, so its features depend on frame order. VideoMAE K400 loses only 2.2 points when shuffled but 38 points with a single frame. It relies on seeing the different poses of a movement more than on their exact order. With one frame its motion accuracy is 59.45%, close to CLIP at 53.50%, which places its advantage in the change between frames. These controls support the grouping. VideoMAE SSL also drops to 73.33% on appearance classes with a single frame. A clip with no change at all is unusual for a model pre-trained on video, which may explain it.

![](results/confusion_matrices.png)

*Figure 4. Confusion matrices on ordered clips. Rows are true classes and each row sums to one.*

![](results/failure_cases.png)

*Figure 5. Misclassified test videos, two per model.*

**Failure cases.** CLIP reads a squat filmed from the side as a lunge, probably because one bent-knee frame fits both exercises. In the jump rope clip the rope is thin and nearly invisible, which leaves a person jumping. Both VideoMAE models call an outdoor squat clip of the same man a jumping jack. He moves between standing and deep crouching while swinging his arms, so the clip looks busier than a plain squat. VideoMAE K400 reads one tai chi clip, a small figure with bent knees on bright grass, as a squat. VideoMAE SSL labels a seated guitarist as jump rope, possibly because the strumming arm repeats a small circular motion.

## 5. AI Coding Tool Audit

The tool used was Claude Code with Claude Sonnet 5.5. It sped up three tasks.

- Turning the assignment into a list of experiments and checking the paper numbers against the PDF.
- Writing the data loading, linear probing, benchmarking, plotting and report code.
- Building an offline test with synthetic videos and tiny random models, so the notebook could be checked before the real run.

**Debugging case, decoder weights.** The first real run stopped while loading the self-supervised checkpoint with a `KeyError` for `decoder.decoder_layers.0.attention.attention.query.bias`. That file also holds the pre-training decoder with its own `q_bias` and `v_bias`, and the AI-written loader tried to copy them into a model that has only an encoder. The offline test had missed this because its stand-in checkpoint contained no decoder. The name of the missing key in the traceback pointed to the cause. The fix skips pre-training weights and counts only the biases that are copied. A check against the real file confirmed 24 restored biases and encoder weights identical to the checkpoint.

## 6. Conclusion

An 8 GB laptop GPU was enough to evaluate the released VideoMAE checkpoints, while repeating their pre-training would take weeks to months. With a linear head the self-supervised checkpoint reaches 72.98% against the paper's 96.1%, and the Kinetics-supervised checkpoint reaches 96.88%. VideoMAE's lead over CLIP comes from the motion classes. The next step toward the paper number is to fine-tune the whole self-supervised encoder on UCF101, using gradient accumulation to reach the paper's batch size.
