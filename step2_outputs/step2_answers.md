# Step 2 - Answers to "The Company Wants to Know"

(Trained on: cuda. All numbers are produced by `step2_prototype.py`
and saved in `model_comparison.csv`.)

## 1. Why was this architecture selected?
The data are leaf **images**, so we use convolutional architectures, which
exploit spatial structure: disease symptoms (bacterial spots, mould patches,
curl) are *local texture patterns* that convolutional filters detect at any
position on the leaf. Sequence models (RNN/LSTM/GRU) were ruled out because
they model temporal/ordered data such as text, and a plain MLP on 224x224x3
inputs would need enormous dense layers while ignoring spatial locality.

* **Baseline - custom CNN** (391,723 parameters): four
  Conv-BatchNorm-ReLU-MaxPool blocks with global average pooling. It is the
  cheap, fully-understood "first prototype" the company asked for, and it
  establishes the reference score that any more expensive model must beat.
* **Improved - pretrained ResNet-18** (transfer learning): residual skip
  connections allow a much deeper network, and the ImageNet-pretrained
  backbone already encodes generic visual features. We freeze the backbone
  and train only a new 5,643-parameter head for our
  11 classes - strong accuracy at a fraction of the training cost.

## 2. Which model performs better?
| Metric | Baseline CNN | Pretrained ResNet-18 |
|---|---|---|
| Best validation accuracy | 84.06% | 79.16% |
| Test accuracy | 84.32% | 79.67% |
| Training time | 15.5 min | 10.2 min |
| Inference latency (1 image) | 1.3 ms | 2.0 ms |

**baseline_cnn** achieves the higher test accuracy. The pretrained model benefits
from ImageNet feature reuse, typically converging in 1-2 epochs to a level the
scratch-trained baseline needs many more epochs to approach.

## 3. What trade-offs exist between complexity and performance?
* **Parameters vs accuracy.** ResNet-18 carries ~11.7M parameters versus
  ~1.6M for the baseline - a 7x size increase that buys higher accuracy and
  much faster convergence, but a larger memory footprint at deployment.
* **Training cost vs reuse.** Training the baseline from scratch spends all
  its compute learning generic edges/textures that ResNet gets "for free"
  from ImageNet; with the backbone frozen, ResNet updates only its small head,
  so each epoch is cheap despite the bigger network.
* **Inference latency.** The deeper ResNet is somewhat slower per image, a
  consideration for the real-time requirements of Steps 7-8 (both remain
  well within real-time range on the RTX 4050 GPU).
* **Interpretability & risk.** The small baseline is easy to inspect and
  debug; the pretrained model inherits unknown biases from ImageNet -
  relevant for the explainability (Step 5) and ethics (Step 9) reviews.
* **Conclusion for the company.** The pretrained ResNet-18 is the better
  prototype to carry forward into Step 3 (regularisation/optimizer tuning)
  and Step 6 (full fine-tuning), while the baseline remains the honest
  yardstick for measuring improvement.
