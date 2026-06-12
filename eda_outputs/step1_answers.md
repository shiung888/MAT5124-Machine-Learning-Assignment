# Step 1 - Answers to "The Company Wants to Know"

## 1. Why was the data cleaned this way?
The raw archive mixes image resolutions (256x256, 227x227, up to ~1600 px) and
a few non-RGB (RGBA) files. We therefore: (a) verified every file and dropped
corrupt/truncated images that would crash training; (b) dropped images smaller
than 32 px because up-scaling them fabricates detail; (c) removed exact
duplicate files to prevent the same leaf leaking across train and test, which
would inflate accuracy; and (d) converted every surviving image to RGB so all
inputs share three consistent colour channels. Non-RGB images were *kept* (just
converted) rather than discarded, preserving valuable training data.

## 2. How does preprocessing improve model learning?
Resizing every image to 224x224 gives the network a fixed
input shape and removes resolution as a spurious cue. Normalising with the
channel mean [0.4553, 0.4797, 0.4124] and std [0.2106, 0.2011, 0.2221] centres the
inputs, which stabilises and speeds up gradient descent. Training-time
augmentation (random crops, flips, rotation, colour jitter) multiplies the
effective dataset and forces the model to recognise disease texture rather than
orientation or lighting, which directly improves generalisation to unseen
real-world photos.

## 3. Is the dataset balanced and reliable?
The dataset has 32,534 clean images across 11 classes.
It is *moderately imbalanced*: the largest class (Late_blight,
3,905) is 3.1x the smallest (powdery_mildew,
1,256). This is large enough to train a deep model reliably, but
the imbalance means plain accuracy can be misleading, so we (a) use a stratified
70/15/15 split to keep class proportions identical across train/val/test, (b)
apply a class-weighted sampler during training, and (c) will report macro
precision/recall/F1 (Step 4) rather than accuracy alone. The images are
high-quality lab/field leaf photos from the public PlantVillage-style tomato
collection, making them reliable for this task, though they are cleaner than
messy farmer phone photos - a limitation noted for the ethics section (Step 9).
