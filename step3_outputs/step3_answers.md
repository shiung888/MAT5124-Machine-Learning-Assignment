# Step 3 - Answers to "The Company Wants to Know"

(Architecture: cnn; trained on cuda. All numbers produced by
`step3_generalization.py`; raw curves in the PNG/JSON outputs.)

## 1. Which optimizer performs best?
Each optimizer trained the *same* model from the *same* seed for
6 epochs:

| Optimizer | LR | Best val accuracy | Time |
|---|---|---|---|
| rmsprop | 0.001 | 78.53% | 12.8 min |
| sgd | 0.01 | 77.00% | 8.7 min |
| adam | 0.001 | 76.83% | 6.0 min |

**RMSPROP** reached the highest validation accuracy and was used
for Phase B. Interpretation: adaptive methods (Adam/RMSProp) scale each
parameter's step by its gradient history, so they converge fastest from
scratch; SGD+momentum uses one global step size, typically starting slower
but often catching up (and sometimes generalizing slightly better) with
longer schedules - a known trade-off we revisit in the recommendations.

## 2. Is the model overfitting or underfitting?
We measure overfitting as the final **train - validation accuracy gap**:

| Run | Final train acc | Final val acc | Gap | Best val acc |
|---|---|---|---|---|
| No regularization | 83.53% | 82.01% | +1.53 pp | 85.14% |
| Fully regularized | 88.99% | 91.35% | -2.36 pp | 91.35% |

The unregularized run shows the classic **overfitting** signature the company
observed in production: training accuracy keeps climbing while validation
accuracy plateaus (gap +1.53 pp). With all techniques active the
gap shrinks to -2.36 pp and the best validation accuracy improves
to 91.35% (test accuracy 91.63%).
The model is **not underfitting**: training accuracy is high and training loss
keeps decreasing, so capacity is sufficient.

## 3. How can generalization be improved?
Techniques implemented and verified in this step:

1. **Dropout 0.5** in the classifier head - prevents
   co-adaptation of features.
2. **L2 weight decay 0.0005** - penalises large weights.
3. **Label smoothing 0.1** - stops the model from becoming
   overconfident on one-hot targets.
4. **Batch normalization** in every conv block - stabilises and regularises.
5. **ReduceLROnPlateau scheduling** (x0.5 after
   2 stalled epochs) - fine steps late in training;
   it ran the full 25 epochs.
6. **Early stopping (patience 4)** - returns the weights from the
   best validation epoch instead of the last, overfit one.
7. **Data augmentation** (Step 1: crops, flips, rotation, colour jitter) -
   active in both runs; the single biggest generalization lever for images.

Further recommendations for the company:
* **Transfer learning / full fine-tuning** of a pretrained backbone (Step 6) -
  pretrained features generalize far better than scratch training.
* **More diverse data** - field photos under varied lighting/backgrounds,
  since the current lab-style images are cleaner than production inputs.
* **Stronger augmentation** (MixUp / CutMix / RandAugment) if the gap returns.
* **Cross-validation** on the final configuration for tighter confidence in
  reported metrics, and continued monitoring after deployment (Step 8).
