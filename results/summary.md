# Results (held-out test sets)

Inria: 25 tiles (tiles 9-13 of 5 cities), scored on full 5000x5000 tiles. UAVid: official test split, 150 frames from 15 flights, at 1920x1080.

Thresholds are tuned on validation only. TTA = test-time augmentation (flipped copies averaged).


## Building footprints (Inria)

| Exp | Model | Params (M) | IoU | Precision | Recall | F1 | IoU with TTA + tuned threshold |
|---|---|---|---|---|---|---|---|
| E0 | Random Forest (classical ML) | - | 0.3715 | 0.4120 | 0.7910 | 0.5418 | 0.4071 |
| E1 | Hackathon U-Net | 24.44 | 0.7395 | 0.8482 | 0.8522 | 0.8502 | 0.7477 |
| E1b | Hackathon U-Net, colour-biased | 24.44 | 0.7344 | 0.8287 | 0.8659 | 0.8469 | 0.7454 |
| E2 | U-Net R34, new pipeline | 24.44 | 0.7689 | 0.8603 | 0.8786 | 0.8694 | 0.7758 |
| E3 | SegFormer-B2, new pipeline | 24.72 | 0.7853 | 0.8681 | 0.8918 | 0.8798 | 0.7890 |
| E5 | SegFormer-B2 + edge head | 24.72 | 0.7892 | 0.8859 | 0.8785 | 0.8822 | 0.7952 |
| E6 | SegFormer-B4 + edge head, all tiles | 61.37 | 0.7828 | 0.8794 | 0.8770 | 0.8782 | 0.7869 |

**E4 = E3 (best validation score) + TTA + tuned threshold: IoU 0.7890.**
 Hackathon model (E1) on the same test set: 0.7395 without TTA (new 0.7853, change +0.0458); 0.7477 with the same TTA + tuned threshold (change +0.0413).


## Drone scene, 8 classes (UAVid)

| Exp | Model | Params (M) | mIoU | Pixel acc. | mIoU with TTA |
|---|---|---|---|---|---|
| E0 | Random Forest (classical ML) | - | 0.2498 | 0.4960 | 0.2498 |
| E1 | Hackathon U-Net | 24.44 | 0.6344 | 0.8491 | 0.6425 |
| E2 | U-Net R34, new pipeline | 24.44 | 0.6670 | 0.8627 | 0.6735 |
| E3 | SegFormer-B2, new pipeline | 24.72 | 0.7004 | 0.8769 | 0.7022 |

**E4 = E3 (best validation score) + TTA: mIoU 0.7022.**
 Hackathon model (E1) on the same test set: 0.6344 without TTA (new 0.7004, change +0.0660); 0.6425 with the same TTA (change +0.0597).

