# DSSGCN Training Pseudocode

The following pseudocode describes the main components of the Disentangled Spectral–Spatial Graph Convolutional Network (DSSGCN) and its training procedures on SEED and SEED-IV. The full mathematical definitions and hyperparameter settings are provided in the Methodology and Implementation Details sections of the manuscript.

## Algorithm 1. Spectral–spatial feature learning and adaptive fusion

**Input:** Differential entropy (DE) features `X`.

**Output:** Fused representation `h_fuse` and emotion predictions `p`.

```text
function DSSGCN(X):
    # Global Spectral Stream
    h_spec ← SpectralMLP(ChannelMixer(X))

    # Global Spatial Stream
    A ← GenerateAdaptiveAdjacency(GATENet, shared random vector)
    H ← ResidualMHGCN(X, ColumnNormalize(A))
    h_spa ← Project(CBAM(H))

    # Adaptive Gated Fusion
    z ← Sigmoid(GateNetwork(h_spec, h_spa))
    h_fuse ← z ⊙ h_spa + (1 − z) ⊙ h_spec
    p ← Softmax(EmotionClassifier(h_fuse))

    return h_fuse, p
```

`⊙` denotes element-wise multiplication. The spectral stream captures global spectral semantics, while the spatial stream models adaptive inter-channel dependencies. The fusion gate dynamically combines both representations.

## Algorithm 2. Unsupervised cross-subject training on SEED

**Input:** EEG features and labels from source subjects, and unlabeled EEG features from the target subject.

**Output:** Trained DSSGCN and target-subject accuracy.

```text
for each evaluated session and each LOSO fold:
    Initialize DSSGCN, domain discriminators and class centers
    Initialize the source feature and prediction-score banks
    Initialize the dynamic adversarial factor ω

    for each training epoch:
        Gradually increase the pseudo-label loss weight λ_pseudo

        for each paired mini-batch (X_s, y_s) and X_t:
            (h_s, p_s) ← DSSGCN(X_s)
            (h_t, p_t) ← DSSGCN(X_t)

            Update the source banks using h_s and p_s
            y_hat_t ← EntropyWeightedKNN(h_t, source banks)

            L_cls ← SupervisedClassificationLoss(p_s, y_s)
            (L_g, L_l) ← GlobalAndLocalAdversarialAlignment(
                              h_s, h_t, p_s, p_t)
            L_adv ← (1 − ω) L_g + ω L_l
            L_pseudo ← PseudoLabelLoss(p_t, y_hat_t)
            L_center ← CenterLoss(h_s, y_s)

            L_total ← L_cls + λ_adv L_adv
                      + λ_pseudo L_pseudo + λ_center L_center
            Optimize DSSGCN and domain discriminators using L_total
            Update the class centers
            Accumulate global and local alignment statistics

        Update ω from the epoch-level alignment statistics

    Evaluate the trained model on the target subject

Report per-session mean and standard deviation across target subjects
```

LOSO denotes leave-one-subject-out evaluation. The kNN procedure retrieves neighbors from the source feature bank in the L2-normalized representation space using cosine similarity and aggregates their prediction scores through entropy-weighted soft voting. Adversarial alignment uses a warm-start gradient reversal mechanism. Target labels are reserved for final performance evaluation.

## Algorithm 3. Supervised target calibration on SEED-IV

**Input:** EEG data from the evaluated target subject and the corresponding trial-level labels.

**Output:** Calibrated DSSGCN and held-out test accuracy.

```text
for each evaluated session and each target subject:
    Split target trials into 30% labeled calibration trials
    and 70% held-out test trials

    Prepare DSSGCN for supervised calibration

    for each calibration epoch:
        for each labeled calibration mini-batch (X_c, y_c):
            (h_c, p_c) ← DSSGCN(X_c)

            L_cls ← SupervisedClassificationLoss(p_c, y_c)
            L_center ← CenterLoss(h_c, y_c)
            L_calib ← L_cls + λ_center L_center

            Optimize the encoder, emotion classifier and center-loss
            parameters using L_calib and differential learning rates

    Evaluate the calibrated model on the held-out test trials

Report per-session mean and standard deviation across target subjects
```

The trial-level split keeps calibration trials and held-out test trials disjoint throughout training and evaluation.
