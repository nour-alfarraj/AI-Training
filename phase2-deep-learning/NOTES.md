# Notes — phase2-deep-learning

Detailed theory notes, Q&A, and the author's originally-recorded results from the training plan — moved out of the code for readability. See the .py files for the implementation.

## deep_learning.py

**Computation graph:** shows the steps and mathematical operations in a neural network — how the input moves through the network to make a prediction and calculate the loss. During backpropagation, it's used to calculate the gradients for the weights.

**Backpropagation:** the process of calculating how much each weight affected the loss. It starts from the loss and moves backward through the network, calculating gradients that gradient descent then uses to update the weights.

**What a deep learning framework does for you:** provides tensors, mathematical operations, automatic differentiation, gradient calculation, and GPU/CPU execution. Without one, you'd have to implement tensor operations, the forward pass, backprop-based gradient calculation, and parameter updates yourself.

**Results — minimizing f(x) = x² - 12x + 36 by gradient descent (20 iterations, learning rate 0.1), three ways:**

| Method | Minimum x found |
|---|---|
| By hand | 5.9308247 |
| TensorFlow (`GradientTape`) | 5.9308248 |
| PyTorch (`.backward()`) | 5.9308248 |

All three agree (true minimum is x=6) — the by-hand and framework implementations compute the same gradient descent.

## mlp.py

**Why does weight initialization need to match the activation function?** Different activations behave differently; suitable initialization keeps activations and gradients stable during training and reduces the risk of vanishing/exploding gradients. He initialization suits ReLU; Xavier initialization is commonly used with Tanh and also works for a linear output layer. This MLP uses He (`kaiming_normal_`) for the ReLU hidden layers and Xavier for the linear output layer.

**Why normalize data a specific way per activation?** Normalization controls feature scale and stabilizes training; ReLU doesn't require one specific method. `TfidfVectorizer` applies L2 normalization by default, scaling each non-zero review vector to an L2 norm of 1.

**Results — mini-batch training + early stopping vs. the original full-batch run:**

| Metric | Before (full-batch) | After (mini-batch, size=100) |
|---|---|---|
| Epochs completed | 20 | 4 (early stopping) |
| Training time | 176.50s | 34.22s |
| Test accuracy | 88.34% | **90.16%** |

Mini-batch training updates weights after each 100-sample batch instead of once per full pass, which is both faster and (here) more accurate. Early stopping monitored validation loss and stopped once it failed to improve for 3 consecutive epochs, restoring the best checkpoint (found at epoch 1). Mini-batching doesn't fix the memory problem, though — the whole dense TF-IDF training matrix is still held in memory regardless of batch size. Caveat: this comparison changes both the training method *and* adds early stopping at once, so the improvement can't be attributed to either change alone.

## mlp_regularization.py

**Vanishing / exploding gradients:**
- *Vanishing:* gradients become extremely small during backprop, so weights get tiny updates and earlier layers learn very slowly or stop learning.
- *Exploding:* gradients become extremely large, causing unstable, oversized weight updates and possible `inf`/`NaN` errors.
- *Cause:* backprop multiplies derivatives across layers — repeated multiplication by small values shrinks gradients, by large values grows them. Floating-point numbers have limited precision/range, so very small values underflow and very large ones overflow.

**Techniques to avoid them:**
1. **ReLU activation** — reduces (but doesn't eliminate) vanishing gradients vs. Sigmoid in many deep networks.
2. **Proper weight initialization** — Xavier for Sigmoid/Tanh, He (Kaiming) for ReLU — keeps activation/gradient scales reasonable.
3. **Gradient clipping** — caps gradient magnitude before the update, reducing explosion risk.
4. **Normalization (e.g. Batch Norm)** — improves stability but doesn't guarantee elimination.

**Main regularization techniques** (reduce overfitting, improve generalization):
1. **L1** — penalizes absolute weight values, can push some weights to exactly zero.
2. **L2 (weight decay)** — penalizes large weights, encourages smaller values generally.
3. **Dropout** — randomly disables neurons during training to reduce over-reliance on any one of them.
4. **Early stopping** — stops when validation loss stops improving, restores the best epoch's weights.
5. **Data augmentation** — creates modified training examples with the same correct label.
6. **Reducing model complexity** — fewer layers/neurons lowers overfitting risk, but too much causes underfitting.

**Experiment setup:** IMDB MLP, TF-IDF with max 10,000 features, split 35,000 train / 5,000 validation / 10,000 test. Architecture: 10,000 → 128 (ReLU) → 64 (ReLU) → 1 logit. The regularized version adds: gradient clipping (max_norm=1.0), dropout p=0.3 after each hidden layer, weight decay=0.0001, and early stopping (patience=3) with best-checkpoint restore based on validation loss — compared against the same architecture with none of those. Loss: `BCEWithLogitsLoss`. Optimizer: Adam, lr=0.001.

Note from the original author: a lower test accuracy for the regularized model wouldn't automatically mean regularization failed — its effect depends on the dataset, architecture, and settings. Gradient magnitudes weren't measured directly here, so this experiment alone can't establish whether vanishing/exploding gradients actually occurred during training.

## cnn.py — CNN theory

- **Convolution:** a kernel slides across the input, computing values to detect patterns. In a 1D CNN for text, it detects patterns across neighboring word embeddings.
- **Kernel size:** how many positions the kernel covers per step. **Stride:** how many positions it moves per step. **Padding:** extra values (often zeros) added around the input to control output size.
- **Pooling:** reduces a feature map by summarizing a region; max pooling keeps the largest value.
- **Receptive field:** the portion of the original input that can influence one output feature value.
- **1D vs. 2D CNN:** 1D moves along one dimension (text, time series); 2D moves along two dimensions (images).
- **Dilated convolution:** adds spacing between kernel elements to cover a wider input region without more parameters (dilation rate 1 = adjacent positions, rate 2 = skip one).

**Receptive field worked example** (`Conv 3x3 stride 1 → MaxPool 2x2 stride 2 → Conv 3x3 stride 1`, theoretical 2D case — the actual model here is 1D for text): starting RF=1, jump=1. Layer 1: RF = 1+(3-1)×1 = 3. Layer 2 (pooling): RF = 3+(2-1)×1 = 4, jump = 1×2 = 2. Layer 3: RF = 4+(3-1)×2 = 8. Final receptive field = 8×8.

## rnn.py — RNN/LSTM/GRU theory

**Recurrent unit & hidden state:** a recurrent unit processes one sequence element at a time; at each step it combines the current input with the previous hidden state to compute a new hidden state. The hidden state is an internal representation carrying information from previous time steps.

**What data RNNs process:** sequential data where order matters — text, time series, audio, event sequences.

**Why not vanilla RNN, and why LSTM/GRU are better:** vanilla RNNs suffer from vanishing gradients, making long-term dependencies hard to learn. LSTM uses gates plus a separate cell state to control information flow and preserve useful information over longer sequences. GRU also uses gates but has no separate cell state. Both are designed to learn long-term dependencies better than vanilla RNNs, though which one wins depends on the task/dataset.

Note: this script's own trailing comment said results hadn't been filled in for the full run yet ("record the actual metrics after completing the full experiment") — the printed accuracy/precision/recall/F1/confusion matrix at runtime are the real numbers; no final figures were recorded in the code itself.

## activation_optimizer.py — results

Tested activations (LeakyReLU, PReLU, SELU, GELU, Softplus, Swish): **Softplus** achieved the highest validation accuracy (**90.28%**). Tested optimizers (SGD, SGD+Momentum, SGD+Nesterov, Adam, RMSProp, AMSGrad): **RMSProp** achieved the highest validation accuracy (**90.64%**). Final model combined Softplus + RMSProp: **test accuracy 90.40%, test loss 0.2462**. Conclusion: Softplus and RMSProp performed best under the tested settings (full results in `activation_results.csv` / `optimizer_results.csv`).

## transformer_model.py

**What is a Transformer?** A neural network architecture that uses attention to learn relationships between tokens in a sequence; unlike an LSTM, self-attention processes token representations in parallel rather than step by step.

**What the Embedding layer does:** maps each token ID to a trainable dense vector, updated during training to learn useful word representations.

**What self-attention is:** lets each token assign different importance weights to every other token in the same sequence, using learned Query, Key, and Value projections: `Attention(Q, K, V) = softmax(QKᵀ / √d_k) V`.

**What a CLASS token is:** a special token prepended to the sequence; after self-attention, its representation is used for classification (standard trick so there's one fixed position to read the "whole-sequence" representation from).

**What positional encoding is for:** self-attention doesn't inherently encode token order, so positional embeddings (added to token embeddings) provide that position information.

**Why compare three models:** LSTM is the baseline; model 2 swaps in self-attention (no positional info) to isolate attention's effect; model 3 adds learnable positional embeddings to see whether explicit position information helps sentiment classification specifically.

**Results:**

| Model | Accuracy | F1-score |
|---|---|---|
| LSTM (baseline) | 85.76% | 85.36% |
| Self-attention (no positional encoding) | **86.92%** | **87.15%** |
| Self-attention + positional embeddings | 86.98% | 86.62% |

Self-attention without positional encoding achieved the highest F1-score. Adding positional embeddings gave a very small accuracy bump but didn't improve F1 (precision rose, recall fell) — positional encoding had a limited, mixed effect on this particular task.

## pretrained_models.py — pretraining vs. transfer learning vs. fine-tuning

- **Pretraining:** training a model on a large dataset with a general learning objective before using it for a specific task (e.g. BERT learns language representations by predicting masked words).
- **Transfer learning:** reusing knowledge a model learned on one task/dataset to help solve another (e.g. reusing a pretrained BERT for sentiment analysis instead of training from scratch).
- **Fine-tuning:** a type of transfer learning where a pretrained model is trained further on a target dataset, updating its weights to adapt to the new task (e.g. fine-tuning just the last two layers of BERT for classification).

In this exercise I initialized a small BERT model with BertConfig and trained it on IMDB. Fine-tuning is covered here as a concept. The CSV files are generated locally when the script runs.

## Original IMDB runs

I recorded these results during training in `transformer_model_comparison.csv`. The LSTM here is part of the comparison in `transformer_model.py`. The separate one-epoch run in `rnn.py` has its own results.

| Model | Accuracy | F1 |
|---|---:|---:|
| LSTM | 85.76% | 0.8536 |
| Self-attention without positional encoding | 86.92% | 0.8715 |
| Self-attention with positional encoding | 86.98% | 0.8662 |

Positional encoding gave slightly higher accuracy in this run, while F1 was higher without it. The 0.06 percentage point accuracy difference is too small to draw a general conclusion from one run.

In a separate experiment, the randomly initialized BERT classifier reached 50% test accuracy after three epochs (`bert_from_scratch_test_results.csv`). This baseline did not establish an advantage over the simpler models. The original CSV files are kept locally.
