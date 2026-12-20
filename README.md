# Deep Learning from Scratch

My personal journey to learn deep learning from the ground up through mathematical derivations, implementations and experiments. This repository follows an 18-phase roadmap, from mathematical foundations to LLMs, generative models, reinforcement learning and clinical AI.

All code, comments, documentation and commit messages will be written in English. After every implementation, I will update this README with code links, run instructions, results and lessons learned.

## Progress

No implementations have been added yet. All tasks and papers below are pending. Checkboxes will be updated as work is completed; watching a lecture alone does not establish mastery.

## How I Will Study

1. Learn in three layers: intuition → mathematics → code.
2. Implement each main concept in NumPy or plain PyTorch before comparing it with an established library.
3. Read papers using Keshav's three-pass method. For papers marked **Implement**, build a minimal version, aiming for roughly 100–300 lines where appropriate.
4. Produce a concrete output every week: code, notes, an experiment report or a short article. Organize implementations by phase as they are added.
5. Turn important derivations, such as softmax gradients, ELBO, Bellman equations and attention scaling, into Anki cards and review them weekly.
6. Advance when the phase's completion criterion is met. Move quickly through familiar material, but still check the criterion.

### Study Pace

The source roadmap budgets 12–15 hours per week: 45% coding, 30% theory, 15% papers and 10% review and writing. Phase estimates use 13.5 hours per week. Its approximate overall estimate is 17–21 months, with Phases 0–5 taking roughly 6–7 months; these are planning estimates rather than deadlines.

Prioritize **Core** and **Critical for the goal** phases. **Further study** phases can run alongside graduate coursework. Start the **Parallel** systems and research phase immediately and continue throughout.

Track study date, phase, hours and a short note. Compare actual pace over the last four weeks with the plan, and revise estimates as evidence accumulates. Treat hours spent on the parallel phase separately when estimating sequential completion. This README tracks completion manually; the HTML roadmap's interactive timer and browser synchronization are not part of the Markdown document.

## Roadmap Overview

| Phase | Topic | Priority | Estimated duration |
| --- | --- | --- | --- |
| 0 | [Mathematics and Tools](#phase-0) | Core | 4–6 weeks |
| 1 | [Classical Machine Learning](#phase-1) | Core | 3–4 weeks |
| 2 | [Neural Networks and Backpropagation from Scratch](#phase-2) | Core | 4–5 weeks |
| 3 | [Training Engineering](#phase-3) | Core | 3–4 weeks |
| 4 | [CNNs and Computer Vision](#phase-4) | Core | 4 weeks |
| 5 | [Sequence Models and Transformers](#phase-5) | Core | 5–6 weeks |
| 6 | [Time Series and Irregularly Sampled Data](#phase-6) | Critical for the goal | 3 weeks |
| 7 | [Large Language Models](#phase-7) | Core | 8–10 weeks |
| 8 | [Efficient Deep Learning: Distillation, Quantization and Pruning](#phase-8) | Further study | 3 weeks |
| 9 | [Generative Models: VAEs, GANs, Diffusion and Flow Matching](#phase-9) | Core | 5–6 weeks |
| 10 | [Self-Supervised and Multimodal Learning](#phase-10) | Further study | 3–4 weeks |
| 11 | [Graph Neural Networks and Geometric Deep Learning](#phase-11) | Further study | 3 weeks |
| 12 | [Uncertainty, Calibration and Distribution Shift](#phase-12) | Critical for the goal | 3 weeks |
| 13 | [Causal Inference](#phase-13) | Critical for the goal | 4–5 weeks |
| 14 | [Reinforcement Learning](#phase-14) | Core | 6–8 weeks |
| 15 | [Interpretability, Fairness and Privacy](#phase-15) | Critical for the goal | 3 weeks |
| 16 | [Specialization: Clinical AI](#phase-16) | Critical for the goal | 6–8 weeks |
| 17 | [Systems and Research Skills](#phase-17) | Parallel | Throughout the journey |

## Detailed Roadmap

Paper checkboxes track the reading and, where marked **Implement**, the accompanying implementation. Numerical accuracy targets are learning goals, not completed results. Resource and paper links are carried over from the supplied roadmap.

<a id="phase-0"></a>

### Phase 0: Mathematics and Tools

**Priority:** Core · **Duration:** 4–6 weeks

**Topics:** Vector spaces, matrix multiplication, rank, eigenvalues and SVD; partial derivatives, the chain rule, Jacobians and matrix calculus; probability, expectation, Bayes, MLE and MAP; entropy, cross-entropy and KL divergence; convex and nonconvex optimization; NumPy broadcasting, PyTorch tensors, Git, Linux and GPU environments.

**Tasks**

- [ ] **Watch:** Watch the Essence of Linear Algebra series; solve 2–3 problems after each episode.
- [ ] **Read:** Read Mathematics for Machine Learning (MML), Chapters 2–4: linear algebra, analytic geometry and matrix decompositions.
- [ ] **Read:** Read MML Chapters 5–6 on vector calculus and probability, plus The Matrix Calculus You Need for Deep Learning.
- [ ] **Code:** Derive the softmax and cross-entropy gradients by hand and perform a numerical gradient check in NumPy.
- [ ] **Code:** Implement linear and logistic regression from scratch in NumPy using batch gradient descent.
- [ ] **Code:** Implement SVD image compression and PCA.
- [ ] **Read:** Derive MLE for Gaussian and Bernoulli distributions; explain the connection between cross-entropy and negative log-likelihood.
- [ ] **Code:** Solve at least 15 Tensor-Puzzles.
- [ ] **Project:** Set up GPU access (Colab, Kaggle, Modal or UHeM), uv/conda, the Git repository and an experiment folder structure.

**Resources**

- [3Blue1Brown: Essence of Linear Algebra & Calculus](https://www.3blue1brown.com/topics/linear-algebra)
- [MIT 18.06SC Linear Algebra (Gilbert Strang)](https://ocw.mit.edu/courses/18-06sc-linear-algebra-fall-2011/)
- [Mathematics for Machine Learning (Deisenroth et al.)](https://mml-book.github.io/)
- [The Matrix Calculus You Need for Deep Learning](https://explained.ai/matrix-calculus/)
- [Harvard Stat 110 (Joe Blitzstein)](https://projects.iq.harvard.edu/stat110)
- [PyTorch Tutorials](https://docs.pytorch.org/tutorials/)
- [Tensor-Puzzles (Sasha Rush)](https://github.com/srush/Tensor-Puzzles)

**Completion criterion:** Write every tensor shape and gradient formula for a two-layer MLP without referring to notes.

<a id="phase-1"></a>

### Phase 1: Classical Machine Learning

**Priority:** Core · **Duration:** 3–4 weeks

**Topics:** Bias–variance, overfitting and L1/L2 regularization; train/validation/test splits, k-fold cross-validation and leakage; logistic regression, SVMs, decision trees and gradient boosting; ROC-AUC, PR-AUC, calibration and F1; PCA and k-means; generative versus discriminative models.

**Tasks**

- [ ] **Read:** Read the CS229 notes on supervised learning, GLMs, generative models, kernels and regularization.
- [ ] **Read:** Read ISLP Chapters 2, 4, 5 and 6 on classification, resampling and model selection.
- [ ] **Code:** Implement L2-regularized logistic regression from scratch and match scikit-learn's results.
- [ ] **Code:** Implement k-fold and stratified splitting manually; deliberately introduce leakage and measure its effect.
- [ ] **Code:** Plot ROC curves, precision–recall curves and calibration diagrams from scratch.
- [ ] **Project:** Build scikit-learn and XGBoost baselines for a Kaggle tabular competition and write a clean evaluation report.

**Resources**

- [Stanford CS229 Lecture Notes](https://cs229.stanford.edu/main_notes.pdf)
- [An Introduction to Statistical Learning (ISLP)](https://www.statlearning.com/)
- [Probabilistic Machine Learning: An Introduction (Murphy)](https://probml.github.io/pml-book/)
- [Pattern Recognition and Machine Learning (Bishop, 2006)](https://www.microsoft.com/en-us/research/publication/pattern-recognition-machine-learning/)
- [Kaggle Learn](https://www.kaggle.com/learn)

**Completion criterion:** Diagnose overfitting and justify the evaluation split and metrics.

<a id="phase-2"></a>

### Phase 2: Neural Networks and Backpropagation from Scratch

**Priority:** Core · **Duration:** 4–5 weeks

**Topics:** Perceptrons, MLPs and activations; computational graphs and reverse-mode autodiff; vectorized backpropagation; probabilistic interpretations of losses; SGD, momentum, RMSProp and Adam; initialization and activation statistics.

**Tasks**

- [ ] **Watch:** Watch the Zero to Hero micrograd video and recreate the code without looking.
- [ ] **Code:** Add tanh, ReLU, exp and power operations to micrograd; train a small MLP.
- [ ] **Watch:** Watch makemore Parts 1–3: bigrams, MLPs, activations and BatchNorm.
- [ ] **Watch:** Watch makemore Part 4, Becoming a Backprop Ninja, and compute every gradient manually.
- [ ] **Read:** Read Understanding Deep Learning (UDL), Chapters 1–7, and work through the notebooks.
- [ ] **Code:** Implement an MNIST MLP entirely in NumPy: forward pass, backward pass and SGD; target 97%+ accuracy.
- [ ] **Code:** Implement SGD, Momentum, RMSProp and Adam from scratch and compare them on the same problem.
- [ ] **Code:** Compare zero, small random, Xavier and He initialization; plot activation histograms by layer.

**Resources**

- [Andrej Karpathy: Neural Networks: Zero to Hero](https://karpathy.ai/zero-to-hero.html)
- [Understanding Deep Learning (Simon Prince, 2023)](https://udlbook.github.io/udlbook/)
- [CS231n Notes: Backpropagation and Optimization](https://cs231n.github.io/)
- [Dive into Deep Learning](https://d2l.ai/)
- [3Blue1Brown: Neural Networks](https://www.3blue1brown.com/topics/neural-networks)

**Papers**

- [ ] [Learning representations by back-propagating errors](https://www.nature.com/articles/323533a0) — Rumelhart, Hinton, Williams · 1986
- [ ] [Understanding the difficulty of training deep feedforward neural networks](https://proceedings.mlr.press/v9/glorot10a.html) — Glorot & Bengio · 2010 · **Implement**
- [ ] [Delving Deep into Rectifiers (He init)](https://arxiv.org/abs/1502.01852) — He et al. · 2015 · **Implement**
- [ ] [Adam: A Method for Stochastic Optimization](https://arxiv.org/abs/1412.6980) — Kingma & Ba · 2014 · **Implement**

**Completion criterion:** Implement a small network's backward pass without PyTorch and pass numerical gradient checks.

<a id="phase-3"></a>

### Phase 3: Training Engineering

**Priority:** Core · **Duration:** 3–4 weeks

**Topics:** BatchNorm, LayerNorm, Dropout and AdamW; learning-rate schedules, warmup and gradient clipping; fp16/bf16 mixed precision and gradient accumulation; data loaders, augmentation and reproducibility; W&B/MLflow tracking and ablations; double descent and implicit regularization.

**Tasks**

- [ ] **Read:** Read A Recipe for Training Neural Networks and the Deep Learning Tuning Playbook; create a personal debugging checklist.
- [ ] **Code:** Build a plain PyTorch training template with AMP, gradient clipping, learning-rate scheduling, checkpoints, seeds and logging.
- [ ] **Code:** Make overfitting a single batch a standard check for each new model.
- [ ] **Code:** Implement BatchNorm and LayerNorm forward and backward passes from scratch; match PyTorch.
- [ ] **Code:** Compare a learning-rate range test, warmup and cosine scheduling in one plot.
- [ ] **Project:** Write an ablation report on dropout, weight decay, BatchNorm and augmentation; organize results in W&B.
- [ ] **Code:** Profile a training step with torch.profiler and identify the bottleneck.

**Resources**

- [A Recipe for Training Neural Networks (Karpathy)](https://karpathy.github.io/2019/04/25/recipe/)
- [Deep Learning Tuning Playbook (Google)](https://github.com/google-research/tuning_playbook)
- [Deep Learning: Foundations and Concepts (Bishop & Bishop, 2024)](https://www.bishopbook.com/)
- [UvA Deep Learning Tutorials](https://uvadlc-notebooks.readthedocs.io/)

**Papers**

- [ ] [Dropout: A Simple Way to Prevent Overfitting](https://jmlr.org/papers/v15/srivastava14a.html) — Srivastava et al. · 2014 · **Implement**
- [ ] [Batch Normalization](https://arxiv.org/abs/1502.03167) — Ioffe & Szegedy · 2015 · **Implement**
- [ ] [Layer Normalization](https://arxiv.org/abs/1607.06450) — Ba, Kiros, Hinton · 2016 · **Implement**
- [ ] [Decoupled Weight Decay Regularization (AdamW)](https://arxiv.org/abs/1711.05101) — Loshchilov & Hutter · 2017 · **Implement**
- [ ] [Mixed Precision Training](https://arxiv.org/abs/1710.03740) — Micikevicius et al. · 2017
- [ ] [Understanding deep learning requires rethinking generalization](https://arxiv.org/abs/1611.03530) — Zhang et al. · 2016
- [ ] [Deep Double Descent](https://arxiv.org/abs/1912.02292) — Nakkiran et al. · 2019

**Completion criterion:** Systematically identify why a loss explodes or fails to decrease, aiming to find the cause within half an hour.

<a id="phase-4"></a>

### Phase 4: CNNs and Computer Vision

**Priority:** Core · **Duration:** 4 weeks

**Topics:** Convolution, padding, stride and receptive fields; im2col and convolution backward passes; pooling, residual connections and normalization placement; transfer learning; U-Net segmentation and detection basics; saliency and Grad-CAM.

**Tasks**

- [ ] **Watch:** Watch CS231n lectures on CNNs, architectures, training, detection and segmentation.
- [ ] **Code:** Complete CS231n Assignments 1–2: kNN, SVM, softmax, two-layer networks and convolutional layers.
- [ ] **Code:** Implement conv2d forward/backward with im2col in NumPy and compare with PyTorch.
- [ ] **Code:** Implement ResNet-18 from scratch and target 93%+ accuracy on CIFAR-10.
- [ ] **Code:** Implement U-Net from scratch and train on a medical segmentation dataset; the roadmap suggests ISIC or MedMNIST, so check that the chosen dataset provides segmentation labels.
- [ ] **Code:** Implement Grad-CAM and visualize where the model attends.

**Resources**

- [Stanford CS231n](https://cs231n.stanford.edu/)
- [CS231n Lecture Notes](https://cs231n.github.io/)
- [Dive into Deep Learning, Chapters 7–8](https://d2l.ai/)
- [fast.ai Practical Deep Learning](https://course.fast.ai/)

**Papers**

- [ ] [Gradient-Based Learning Applied to Document Recognition (LeNet)](http://yann.lecun.com/exdb/publis/pdf/lecun-98.pdf) — LeCun et al. · 1998
- [ ] [ImageNet Classification with Deep CNNs (AlexNet)](https://proceedings.neurips.cc/paper_files/paper/2012/hash/c399862d3b9d6b76c8436e924a68c45b-Abstract.html) — Krizhevsky, Sutskever, Hinton · 2012
- [ ] [Very Deep Convolutional Networks (VGG)](https://arxiv.org/abs/1409.1556) — Simonyan & Zisserman · 2014
- [ ] [Deep Residual Learning (ResNet)](https://arxiv.org/abs/1512.03385) — He et al. · 2015 · **Implement**
- [ ] [U-Net](https://arxiv.org/abs/1505.04597) — Ronneberger et al. · 2015 · **Implement**
- [ ] [Grad-CAM](https://arxiv.org/abs/1610.02391) — Selvaraju et al. · 2016 · **Implement**
- [ ] [An Image is Worth 16x16 Words (ViT)](https://arxiv.org/abs/2010.11929) — Dosovitskiy et al. · 2020 · **Implement**

**Completion criterion:** Choose and train an architecture for a computer vision problem and analyze its errors visually.

<a id="phase-5"></a>

### Phase 5: Sequence Models and Transformers

**Priority:** Core · **Duration:** 5–6 weeks

**Topics:** Word embeddings, RNNs, LSTMs and vanishing gradients; seq2seq and attention; self-attention, multi-head attention, causal masking and RoPE; BPE and byte-level tokenization; BERT versus GPT; sampling, temperature and KV caching.

**Tasks**

- [ ] **Watch:** Watch CS224n lectures on word vectors, RNNs/LSTMs, attention and transformers.
- [ ] **Code:** Implement character-level RNN and LSTM models from scratch and generate short text.
- [ ] **Code:** Implement a BPE tokenizer from scratch, train it on a Turkish corpus and compare it with tiktoken.
- [ ] **Code:** Implement a transformer from scratch with multi-head attention, causal masking, RoPE, pre-norm and weight tying.
- [ ] **Project:** Train a small GPT on Turkish text and report loss curves and generated examples.
- [ ] **Code:** Implement inference with a KV cache and measure the speed difference.
- [ ] **Watch:** Follow Let's Reproduce GPT-2 (124M) and build a personal implementation.

**Resources**

- [Stanford CS224n: NLP with Deep Learning](https://web.stanford.edu/class/cs224n/)
- [Zero to Hero: Let's build GPT, GPT tokenizer, Reproduce GPT-2](https://karpathy.ai/zero-to-hero.html)
- [The Illustrated Transformer (Jay Alammar)](https://jalammar.github.io/illustrated-transformer/)
- [The Annotated Transformer (Harvard NLP)](https://nlp.seas.harvard.edu/annotated-transformer/)
- [Karpathy blog: microgpt (2026)](https://karpathy.github.io/)
- [Umar Jamil (YouTube)](https://www.youtube.com/@umarjamilai)

**Papers**

- [ ] [Efficient Estimation of Word Representations (word2vec)](https://arxiv.org/abs/1301.3781) — Mikolov et al. · 2013
- [ ] [Long Short-Term Memory](https://www.bioinf.jku.at/publications/older/2604.pdf) — Hochreiter & Schmidhuber · 1997 · **Implement**
- [ ] [Sequence to Sequence Learning with Neural Networks](https://arxiv.org/abs/1409.3215) — Sutskever et al. · 2014
- [ ] [Neural Machine Translation by Jointly Learning to Align and Translate](https://arxiv.org/abs/1409.0473) — Bahdanau et al. · 2014 · **Implement**
- [ ] [Attention Is All You Need](https://arxiv.org/abs/1706.03762) — Vaswani et al. · 2017 · **Implement**
- [ ] [BERT](https://arxiv.org/abs/1810.04805) — Devlin et al. · 2018
- [ ] [Language Models are Unsupervised Multitask Learners (GPT-2)](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf) — Radford et al. · 2019 · **Implement**
- [ ] [RoFormer: Rotary Position Embedding](https://arxiv.org/abs/2104.09864) — Su et al. · 2021 · **Implement**

**Completion criterion:** Write and train a decoder-only transformer from an empty file and explain every line.

<a id="phase-6"></a>

### Phase 6: Time Series and Irregularly Sampled Data

**Priority:** Critical for the goal · **Duration:** 3 weeks

**Topics:** Stationarity, autocorrelation and ARIMA; MCAR/MAR/MNAR missingness; masks, time-delta features and GRU-D; Neural ODEs and continuous-time models; temporal CNNs and transformer forecasting; survival and time-to-event analysis.

**Tasks**

- [ ] **Read:** Read Forecasting: Principles and Practice, Chapters 1–9, covering stationarity, ARIMA and evaluation.
- [ ] **Code:** Generate synthetic irregular time series and train a GRU using missingness masks and time-delta features.
- [ ] **Code:** Implement GRU-D from scratch and compare with a forward-fill baseline.
- [ ] **Code:** Train a simple Neural ODE with torchdiffeq to learn spiral dynamics.
- [ ] **Code:** Perform survival analysis with Cox regression and DeepSurv; compute the C-index and calibration.
- [ ] **Project:** Compare a masked RNN with a transformer for mortality prediction on PhysioNet 2012 Challenge data.

**Resources**

- [Forecasting: Principles and Practice (Hyndman & Athanasopoulos)](https://otexts.com/fpp3/)
- [torchdiffeq](https://github.com/rtqichen/torchdiffeq)
- [pycox](https://github.com/havakv/pycox)
- [Nixtla neuralforecast](https://github.com/Nixtla/neuralforecast)

**Papers**

- [ ] [Recurrent Neural Networks for Multivariate Time Series with Missing Values (GRU-D)](https://arxiv.org/abs/1606.01865) — Che et al. · 2016 · **Implement**
- [ ] [Neural Ordinary Differential Equations](https://arxiv.org/abs/1806.07366) — Chen et al. · 2018 · **Implement**
- [ ] [DeepSurv](https://arxiv.org/abs/1606.00931) — Katzman et al. · 2016 · **Implement**
- [ ] [Temporal Fusion Transformers](https://arxiv.org/abs/1912.09363) — Lim et al. · 2019
- [ ] [Multi-Time Attention Networks for Irregularly Sampled Time Series](https://arxiv.org/abs/2101.10318) — Shukla & Marlin · 2021

**Completion criterion:** Represent and model incomplete, irregular clinical time series correctly and evaluate survival predictions.

<a id="phase-7"></a>

### Phase 7: Large Language Models

**Priority:** Core · **Duration:** 8–10 weeks

**Topics:** Filtering and deduplication pipelines; scaling laws and compute-optimal training; DDP, FSDP/ZeRO, tensor and pipeline parallelism; SFT, LoRA/QLoRA, RLHF, DPO and GRPO; inference optimization; MoE, long context, reasoning and evaluation.

**Tasks**

- [ ] **Watch:** Watch CS336 lectures in order: tokenization, architecture, GPUs, parallelism, scaling, data and alignment.
- [ ] **Code:** Complete CS336 Assignment 1: BPE, transformer, optimizer and training loop.
- [ ] **Code:** Complete CS336 Assignment 2: profiling, FlashAttention-2 in Triton and distributed training.
- [ ] **Code:** Complete CS336 Assignments 3–4: scaling-law experiments, data filtering and deduplication.
- [ ] **Code:** Complete CS336 Assignment 5: SFT and RL for reasoning with GRPO; optionally implement DPO.
- [ ] **Code:** Implement LoRA from scratch and fine-tune a small open model.
- [ ] **Project:** Run nanochat end to end at a budget-appropriate scale and document each stage.
- [ ] **Read:** Read the Ultra-Scale Playbook and try DDP and FSDP on a small model.

**Resources**

- [Stanford CS336: Language Modeling from Scratch](https://cs336.stanford.edu/)
- [Build a Large Language Model (From Scratch), Raschka](https://github.com/rasbt/LLMs-from-scratch)
- [nanochat (Karpathy)](https://github.com/karpathy/nanochat)
- [The Ultra-Scale Playbook (Hugging Face)](https://huggingface.co/spaces/nanotron/ultrascale-playbook)
- [How to Scale Your Model (Google DeepMind)](https://jax-ml.github.io/scaling-book/)
- [Hugging Face LLM Course](https://huggingface.co/learn/llm-course)

**Papers**

- [ ] [Language Models are Few-Shot Learners (GPT-3)](https://arxiv.org/abs/2005.14165) — Brown et al. · 2020
- [ ] [Scaling Laws for Neural Language Models](https://arxiv.org/abs/2001.08361) — Kaplan et al. · 2020 · **Implement**
- [ ] [Training Compute-Optimal LLMs (Chinchilla)](https://arxiv.org/abs/2203.15556) — Hoffmann et al. · 2022 · **Implement**
- [ ] [ZeRO: Memory Optimizations Toward Training Trillion Parameter Models](https://arxiv.org/abs/1910.02054) — Rajbhandari et al. · 2019
- [ ] [FlashAttention](https://arxiv.org/abs/2205.14135) — Dao et al. · 2022 · **Implement**
- [ ] [LoRA: Low-Rank Adaptation](https://arxiv.org/abs/2106.09685) — Hu et al. · 2021 · **Implement**
- [ ] [Training LMs to Follow Instructions (InstructGPT)](https://arxiv.org/abs/2203.02155) — Ouyang et al. · 2022
- [ ] [Direct Preference Optimization (DPO)](https://arxiv.org/abs/2305.18290) — Rafailov et al. · 2023 · **Implement**
- [ ] [Switch Transformers (MoE)](https://arxiv.org/abs/2101.03961) — Fedus et al. · 2021
- [ ] [LLaMA](https://arxiv.org/abs/2302.13971) — Touvron et al. · 2023
- [ ] [Chain-of-Thought Prompting](https://arxiv.org/abs/2201.11903) — Wei et al. · 2022
- [ ] [DeepSeekMath (GRPO)](https://arxiv.org/abs/2402.03300) — Shao et al. · 2024 · **Implement**
- [ ] [DeepSeek-R1](https://arxiv.org/abs/2501.12948) — DeepSeek-AI · 2025
- [ ] [Mamba: Linear-Time Sequence Modeling](https://arxiv.org/abs/2312.00752) — Gu & Dao · 2023

**Completion criterion:** Estimate LLM training costs in FLOPs, memory and time, and carry out each training stage independently.

<a id="phase-8"></a>

### Phase 8: Efficient Deep Learning: Distillation, Quantization and Pruning

**Priority:** Further study · **Duration:** 3 weeks

**Topics:** Knowledge distillation; PTQ/QAT, INT8/INT4, GPTQ and AWQ; pruning and sparsity; LoRA/QLoRA; speculative decoding, PagedAttention and continuous batching; FLOPs and memory bandwidth costs.

**Tasks**

- [ ] **Watch:** Watch efficientml.ai lectures on quantization, pruning and distillation.
- [ ] **Code:** Distill a ResNet into a smaller student model and report accuracy versus model size.
- [ ] **Code:** Implement per-tensor and per-channel INT8 post-training quantization from scratch and measure error.
- [ ] **Code:** Apply magnitude pruning and fine-tuning; plot accuracy against sparsity.
- [ ] **Code:** Implement speculative decoding from scratch for a small LLM and measure speedup.
- [ ] **Project:** Quantize an open LLM with GPTQ/AWQ and GGUF; compare speed, memory and quality in vLLM and llama.cpp.

**Resources**

- [MIT 6.5940 TinyML and Efficient Deep Learning (Song Han)](https://efficientml.ai/)
- [Hugging Face: Quantization](https://huggingface.co/docs/transformers/main/en/quantization/overview)
- [vLLM](https://github.com/vllm-project/vllm)
- [llama.cpp](https://github.com/ggml-org/llama.cpp)

**Papers**

- [ ] [Distilling the Knowledge in a Neural Network](https://arxiv.org/abs/1503.02531) — Hinton, Vinyals, Dean · 2015 · **Implement**
- [ ] [Deep Compression](https://arxiv.org/abs/1510.00149) — Han, Mao, Dally · 2015
- [ ] [LLM.int8()](https://arxiv.org/abs/2208.07339) — Dettmers et al. · 2022
- [ ] [GPTQ](https://arxiv.org/abs/2210.17323) — Frantar et al. · 2022
- [ ] [AWQ](https://arxiv.org/abs/2306.00978) — Lin et al. · 2023
- [ ] [QLoRA](https://arxiv.org/abs/2305.14314) — Dettmers et al. · 2023 · **Implement**
- [ ] [Fast Inference from Transformers via Speculative Decoding](https://arxiv.org/abs/2211.17192) — Leviathan et al. · 2022 · **Implement**
- [ ] [Efficient Memory Management for LLM Serving (PagedAttention)](https://arxiv.org/abs/2309.06180) — Kwon et al. · 2023

**Completion criterion:** Choose a technique that fits a model onto target hardware and measure its effect on quality.

<a id="phase-9"></a>

### Phase 9: Generative Models: VAEs, GANs, Diffusion and Flow Matching

**Priority:** Core · **Duration:** 5–6 weeks

**Topics:** Latent-variable models, ELBO and VAEs; GANs and adversarial training; DDPM, score matching and SDEs; flow matching and ODE sampling; classifier-free guidance, latent diffusion and DiT; contrastive learning and CLIP.

**Tasks**

- [ ] **Read:** Read the MIT 6.S184 notes from start to finish and work through the derivations independently.
- [ ] **Code:** Implement a VAE on MNIST from scratch and log the ELBO terms separately.
- [ ] **Code:** Train a DCGAN; observe and document mode collapse.
- [ ] **Code:** Implement DDPM from scratch, including the noise schedule, U-Net and sampling.
- [ ] **Code:** Implement flow matching on 2D toy data, extend it to images and add classifier-free guidance.
- [ ] **Project:** Complete the 6.S184 labs: build a small latent diffusion model with a VAE and DiT.

**Resources**

- [MIT 6.S184: Flow Matching and Diffusion Models (2026)](https://diffusion.csail.mit.edu/2026/)
- [Stanford CS236: Deep Generative Models](https://deepgenerativemodels.github.io/)
- [Understanding Deep Learning, Chapters 14–18](https://udlbook.github.io/udlbook/)
- [Lilian Weng: What are Diffusion Models?](https://lilianweng.github.io/posts/2021-07-11-diffusion-models/)

**Papers**

- [ ] [Auto-Encoding Variational Bayes (VAE)](https://arxiv.org/abs/1312.6114) — Kingma & Welling · 2013 · **Implement**
- [ ] [Generative Adversarial Nets](https://arxiv.org/abs/1406.2661) — Goodfellow et al. · 2014 · **Implement**
- [ ] [Denoising Diffusion Probabilistic Models](https://arxiv.org/abs/2006.11239) — Ho, Jain, Abbeel · 2020 · **Implement**
- [ ] [Score-Based Generative Modeling through SDEs](https://arxiv.org/abs/2011.13456) — Song et al. · 2020
- [ ] [High-Resolution Image Synthesis with Latent Diffusion](https://arxiv.org/abs/2112.10752) — Rombach et al. · 2021
- [ ] [Flow Matching for Generative Modeling](https://arxiv.org/abs/2210.02747) — Lipman et al. · 2022 · **Implement**
- [ ] [Scalable Diffusion Models with Transformers (DiT)](https://arxiv.org/abs/2212.09748) — Peebles & Xie · 2022
- [ ] [Learning Transferable Visual Models (CLIP)](https://arxiv.org/abs/2103.00020) — Radford et al. · 2021

**Completion criterion:** Derive diffusion and flow-matching losses and explain their relationship.

<a id="phase-10"></a>

### Phase 10: Self-Supervised and Multimodal Learning

**Priority:** Further study · **Duration:** 3–4 weeks

**Topics:** Pretext tasks and InfoNCE; SimCLR, MoCo and BYOL; representation collapse; MAE masked modeling; DINO/DINOv2 self-distillation; CLIP and vision-language architectures; linear probes and fine-tuning.

**Tasks**

- [ ] **Read:** Read A Cookbook of Self-Supervised Learning and compare method families in a personal table.
- [ ] **Code:** Implement SimCLR on CIFAR-10 from scratch, including InfoNCE; evaluate with a linear probe.
- [ ] **Code:** Implement MAE with a small ViT and measure the effect of the masking ratio.
- [ ] **Code:** Build a mini CLIP with small image and text encoders, contrastive training and zero-shot classification.
- [ ] **Project:** Pretrain on unlabeled chest X-rays, such as NIH ChestX-ray14, and fine-tune with few labels; compare with a supervised baseline.

**Resources**

- [A Cookbook of Self-Supervised Learning (Balestriero et al., 2023)](https://arxiv.org/abs/2304.12210)
- [Lilian Weng: Self-Supervised Representation Learning](https://lilianweng.github.io/posts/2019-11-10-self-supervised/)
- [Lilian Weng: Contrastive Representation Learning](https://lilianweng.github.io/posts/2021-05-31-contrastive/)
- [Hugging Face: Vision Language Models Explained](https://huggingface.co/blog/vlms)

**Papers**

- [ ] [A Simple Framework for Contrastive Learning (SimCLR)](https://arxiv.org/abs/2002.05709) — Chen et al. · 2020 · **Implement**
- [ ] [Momentum Contrast (MoCo)](https://arxiv.org/abs/1911.05722) — He et al. · 2019
- [ ] [Bootstrap Your Own Latent (BYOL)](https://arxiv.org/abs/2006.07733) — Grill et al. · 2020
- [ ] [Masked Autoencoders Are Scalable Vision Learners (MAE)](https://arxiv.org/abs/2111.06377) — He et al. · 2021 · **Implement**
- [ ] [Emerging Properties in Self-Supervised Vision Transformers (DINO)](https://arxiv.org/abs/2104.14294) — Caron et al. · 2021
- [ ] [Visual Instruction Tuning (LLaVA)](https://arxiv.org/abs/2304.08485) — Liu et al. · 2023

**Completion criterion:** Explain why an SSL method avoids collapse and learn useful representations from unlabeled data.

<a id="phase-11"></a>

### Phase 11: Graph Neural Networks and Geometric Deep Learning

**Priority:** Further study · **Duration:** 3 weeks

**Topics:** Graph representations, adjacency matrices and Laplacians; message passing; GCN, GraphSAGE and GAT; over-smoothing; Weisfeiler–Lehman expressivity and GIN; invariance, equivariance and geometric deep learning.

**Tasks**

- [ ] **Read:** Read the Distill GNN introduction and the GNN chapters of Hamilton's book.
- [ ] **Watch:** Watch the CS224W lectures on graph neural networks.
- [ ] **Code:** Implement GCN from scratch in plain PyTorch using sparse matrix multiplication and train on Cora.
- [ ] **Code:** Implement GAT and GIN; measure over-smoothing as depth increases.
- [ ] **Project:** Use PyTorch Geometric for molecular property prediction on MoleculeNet or a drug-interaction graph.

**Resources**

- [Stanford CS224W: Machine Learning with Graphs](https://web.stanford.edu/class/cs224w/)
- [Graph Representation Learning (William Hamilton)](https://www.cs.mcgill.ca/~wlh/grl_book/)
- [A Gentle Introduction to GNNs (Distill)](https://distill.pub/2021/gnn-intro/)
- [Geometric Deep Learning (Bronstein et al.)](https://geometricdeeplearning.com/)
- [PyTorch Geometric](https://pytorch-geometric.readthedocs.io/)

**Papers**

- [ ] [Semi-Supervised Classification with Graph Convolutional Networks](https://arxiv.org/abs/1609.02907) — Kipf & Welling · 2016 · **Implement**
- [ ] [Graph Attention Networks](https://arxiv.org/abs/1710.10903) — Veličković et al. · 2017 · **Implement**
- [ ] [Neural Message Passing for Quantum Chemistry](https://arxiv.org/abs/1704.01212) — Gilmer et al. · 2017
- [ ] [How Powerful are Graph Neural Networks? (GIN)](https://arxiv.org/abs/1810.00826) — Xu et al. · 2018 · **Implement**
- [ ] [Geometric Deep Learning: Grids, Groups, Graphs, Geodesics, and Gauges](https://arxiv.org/abs/2104.13478) — Bronstein et al. · 2021

**Completion criterion:** Express message passing as a general framework and explain when a graph representation fits a problem.

<a id="phase-12"></a>

### Phase 12: Uncertainty, Calibration and Distribution Shift

**Priority:** Critical for the goal · **Duration:** 3 weeks

**Topics:** Aleatoric and epistemic uncertainty; Bayesian neural networks and variational inference; MC Dropout and deep ensembles; ECE, reliability diagrams and temperature scaling; conformal prediction; covariate/label shift, OOD detection and domain adaptation.

**Tasks**

- [ ] **Code:** Compute reliability diagrams and ECE for a classifier; apply temperature scaling.
- [ ] **Code:** Compare MC Dropout with a five-model deep ensemble on out-of-distribution data.
- [ ] **Code:** Implement split conformal prediction from scratch and verify coverage empirically.
- [ ] **Read:** Read the variational inference and Bayesian neural network chapters in Murphy's Probabilistic Machine Learning: Advanced Topics.
- [ ] **Code:** Train a small Bayesian neural network using Bayes by Backprop.
- [ ] **Project:** Use a WILDS dataset, such as Camelyon17, to measure and report the effect of a hospital shift on performance.

**Resources**

- [A Gentle Introduction to Conformal Prediction (Angelopoulos & Bates)](https://arxiv.org/abs/2107.07511)
- [Probabilistic ML: Advanced Topics (Murphy)](https://probml.github.io/pml-book/book2.html)
- [WILDS](https://wilds.stanford.edu/)
- [Uncertainty Baselines (Google)](https://github.com/google/uncertainty-baselines)

**Papers**

- [ ] [On Calibration of Modern Neural Networks](https://arxiv.org/abs/1706.04599) — Guo et al. · 2017 · **Implement**
- [ ] [Dropout as a Bayesian Approximation](https://arxiv.org/abs/1506.02142) — Gal & Ghahramani · 2015 · **Implement**
- [ ] [Simple and Scalable Predictive Uncertainty Estimation using Deep Ensembles](https://arxiv.org/abs/1612.01474) — Lakshminarayanan et al. · 2016 · **Implement**
- [ ] [Weight Uncertainty in Neural Networks (Bayes by Backprop)](https://arxiv.org/abs/1505.05424) — Blundell et al. · 2015 · **Implement**
- [ ] [Can You Trust Your Model's Uncertainty? Evaluating Under Dataset Shift](https://arxiv.org/abs/1906.02530) — Ovadia et al. · 2019
- [ ] [WILDS: A Benchmark of in-the-Wild Distribution Shifts](https://arxiv.org/abs/2012.07421) — Koh et al. · 2020

**Completion criterion:** Quantify confidence in predictions and detect distribution shift.

<a id="phase-13"></a>

### Phase 13: Causal Inference

**Priority:** Critical for the goal · **Duration:** 4–5 weeks

**Topics:** Potential outcomes and counterfactuals; DAGs, d-separation and the backdoor criterion; confounding, selection and collider bias; propensity scores, IPW and doubly robust estimation; CATE and causal ML; g-methods and dynamic treatment regimes.

**Tasks**

- [ ] **Read:** Read What If, Chapters 1–7: definitions, randomization, observational studies and confounding.
- [ ] **Watch:** Complete Brady Neal's causal inference lectures.
- [ ] **Code:** Introduce confounding in synthetic data and compare naive, IPW and doubly robust estimates.
- [ ] **Code:** Estimate CATE with S-, T- and X-learners, first from scratch and then with EconML.
- [ ] **Read:** Read What If, Chapters 19–21, on time-varying treatments and g-methods.
- [ ] **Project:** Define an observational treatment question on MIMIC-IV with a DAG; document assumptions, estimate the effect and perform sensitivity analysis.

**Resources**

- [Causal Inference: What If (Hernán & Robins)](https://miguelhernan.org/whatifbook)
- [Brady Neal: Introduction to Causal Inference](https://www.bradyneal.com/causal-inference-course)
- [Causal Inference for the Brave and True](https://matheusfacure.github.io/python-causality-handbook/)
- [DoWhy](https://github.com/py-why/dowhy)

**Papers**

- [ ] [Estimating Individual Treatment Effect: Generalization Bounds and Algorithms](https://arxiv.org/abs/1606.03976) — Shalit, Johansson, Sontag · 2016 · **Implement**
- [ ] [Metalearners for Estimating Heterogeneous Treatment Effects](https://arxiv.org/abs/1706.03461) — Künzel et al. · 2017 · **Implement**
- [ ] [Double/Debiased Machine Learning](https://arxiv.org/abs/1608.00060) — Chernozhukov et al. · 2016
- [ ] [Toward Causal Representation Learning](https://arxiv.org/abs/2102.11107) — Schölkopf et al. · 2021

**Completion criterion:** Formulate a causal question from observational data, state the assumptions and defend the conditions under which the answer is valid.

<a id="phase-14"></a>

### Phase 14: Reinforcement Learning

**Priority:** Core · **Duration:** 6–8 weeks

**Topics:** MDPs, Bellman equations and dynamic programming; Monte Carlo, TD, Q-learning and SARSA; policy gradients, REINFORCE, actor–critic and PPO; DQN; offline distribution shift, CQL and IQL; off-policy evaluation.

**Tasks**

- [ ] **Read:** Read Sutton & Barto, Chapters 1–6, 9 and 13.
- [ ] **Watch:** Complete David Silver's RL lectures.
- [ ] **Code:** Implement value iteration, policy iteration and tabular Q-learning in GridWorld.
- [ ] **Code:** Implement DQN from scratch with a replay buffer and target network; run CartPole and LunarLander.
- [ ] **Code:** Implement REINFORCE and PPO from scratch; ablate PPO's clipping term.
- [ ] **Watch:** Watch CS285 lectures on policy gradients, actor–critic and offline RL.
- [ ] **Code:** Implement CQL or IQL using Minari/D4RL datasets and compare with behavior cloning.
- [ ] **Read:** Study importance sampling, weighted importance sampling and fitted Q evaluation; implement one OPE method.

**Resources**

- [Reinforcement Learning: An Introduction (Sutton & Barto)](http://incompleteideas.net/book/the-book-2nd.html)
- [David Silver: RL Lectures](https://www.davidsilver.uk/teaching/)
- [OpenAI Spinning Up](https://spinningup.openai.com/)
- [Berkeley CS285: Deep RL (Sergey Levine)](https://rail.eecs.berkeley.edu/deeprlcourse/)
- [Hugging Face Deep RL Course](https://huggingface.co/learn/deep-rl-course)

**Papers**

- [ ] [Human-level control through deep RL (DQN)](https://www.nature.com/articles/nature14236) — Mnih et al. · 2015 · **Implement**
- [ ] [Proximal Policy Optimization](https://arxiv.org/abs/1707.06347) — Schulman et al. · 2017 · **Implement**
- [ ] [Offline RL: Tutorial, Review, and Perspectives](https://arxiv.org/abs/2005.01643) — Levine et al. · 2020
- [ ] [Conservative Q-Learning (CQL)](https://arxiv.org/abs/2006.04779) — Kumar et al. · 2020 · **Implement**
- [ ] [Implicit Q-Learning (IQL)](https://arxiv.org/abs/2110.06169) — Kostrikov et al. · 2021 · **Implement**
- [ ] [Decision Transformer](https://arxiv.org/abs/2106.01345) — Chen et al. · 2021

**Completion criterion:** Implement and debug an RL algorithm from scratch and explain the central risk of offline RL.

<a id="phase-15"></a>

### Phase 15: Interpretability, Fairness and Privacy

**Priority:** Critical for the goal · **Duration:** 3 weeks

**Topics:** SHAP, Integrated Gradients and their limitations; features, circuits and sparse autoencoders; competing fairness criteria; shortcuts and spurious correlations; differential privacy and DP-SGD; federated learning and membership inference.

**Tasks**

- [ ] **Read:** Read Molnar's sections on SHAP, Integrated Gradients and the limitations of explanation methods.
- [ ] **Code:** Implement Integrated Gradients from scratch and compare with SHAP.
- [ ] **Code:** Demonstrate shortcut learning, for example through a marker added to images, and then address it.
- [ ] **Read:** Read the classification criteria in Fairness and Machine Learning; compute subgroup metrics for a model.
- [ ] **Code:** Train with DP-SGD using Opacus and plot the accuracy loss against epsilon.
- [ ] **Code:** Extract and interpret features from a small model using a sparse autoencoder.
- [ ] **Project:** Simulate federated training across three hospitals with Flower and compare with centralized training.

**Resources**

- [Interpretable Machine Learning (Christoph Molnar)](https://christophm.github.io/interpretable-ml-book/)
- [Fairness and Machine Learning (Barocas, Hardt, Narayanan)](https://fairmlbook.org/)
- [The Algorithmic Foundations of Differential Privacy (Dwork & Roth)](https://www.cis.upenn.edu/~aaroth/Papers/privacybook.pdf)
- [Opacus](https://opacus.ai/)
- [Flower](https://flower.ai/)
- [Transformer Circuits Thread](https://transformer-circuits.pub/)

**Papers**

- [ ] [A Unified Approach to Interpreting Model Predictions (SHAP)](https://arxiv.org/abs/1705.07874) — Lundberg & Lee · 2017
- [ ] [Axiomatic Attribution for Deep Networks (Integrated Gradients)](https://arxiv.org/abs/1703.01365) — Sundararajan et al. · 2017 · **Implement**
- [ ] [Sanity Checks for Saliency Maps](https://arxiv.org/abs/1810.03292) — Adebayo et al. · 2018
- [ ] [Shortcut Learning in Deep Neural Networks](https://arxiv.org/abs/2004.07780) — Geirhos et al. · 2020
- [ ] [Dissecting racial bias in an algorithm used to manage the health of populations](https://www.science.org/doi/10.1126/science.aax2342) — Obermeyer et al. · 2019
- [ ] [Deep Learning with Differential Privacy (DP-SGD)](https://arxiv.org/abs/1607.00133) — Abadi et al. · 2016 · **Implement**
- [ ] [Communication-Efficient Learning of Deep Networks from Decentralized Data (FedAvg)](https://arxiv.org/abs/1602.05629) — McMahan et al. · 2016 · **Implement**
- [ ] [Towards Monosemanticity](https://transformer-circuits.pub/2023/monosemantic-features) — Bricken et al. · 2023

**Completion criterion:** Explain a clinical model's decisions, report subgroup differences and assess privacy risks.

<a id="phase-16"></a>

### Phase 16: Specialization: Clinical AI

**Priority:** Critical for the goal · **Duration:** 6–8 weeks

**Topics:** EHR data, ICU time series and MIMIC-IV; medical imaging pipelines; calibration, subgroup analysis and fairness; dynamic treatment regimes and reward design; medical LLM evaluation; reproducibility and reporting standards.

**Tasks**

- [ ] **Project:** Complete CITI training, obtain PhysioNet credentials and request MIMIC-IV access.
- [ ] **Code:** Build an ICU mortality prediction pipeline on MIMIC-IV with a clean cohort, logistic regression/XGBoost baselines and a sequence model.
- [ ] **Code:** Add calibration and subgroup performance analysis.
- [ ] **Code:** Build a simplified replication of the AI Clinician sepsis study using offline RL and off-policy evaluation.
- [ ] **Project:** Write the results as a short research paper and share it with an advisor.

**Resources**

- [PhysioNet: MIMIC-IV](https://physionet.org/content/mimiciv/)
- [Guidelines for RL in healthcare (Gottesman et al., 2019)](https://www.nature.com/articles/s41591-018-0310-5)
- [Do no harm: a roadmap for responsible ML for health care (Wiens et al., 2019)](https://www.nature.com/articles/s41591-019-0548-6)

**Papers**

- [ ] [CheXNet](https://arxiv.org/abs/1711.05225) — Rajpurkar et al. · 2017
- [ ] [The Artificial Intelligence Clinician (sepsis, RL)](https://www.nature.com/articles/s41591-018-0213-5) — Komorowski et al. · 2018 · **Implement**
- [ ] [Large Language Models Encode Clinical Knowledge (Med-PaLM)](https://arxiv.org/abs/2212.13138) — Singhal et al. · 2022

**Completion criterion:** Design and report an end-to-end, defensible experiment on a clinical dataset.

<a id="phase-17"></a>

### Phase 17: Systems and Research Skills

**Priority:** Parallel · **Duration:** Throughout the journey

**Topics:** GPU architecture, memory hierarchy and roofline analysis; CUDA/Triton kernels; profiling and torch.compile; paper reading and reproduction; technical writing and open-source repositories; introductory mechanistic interpretability.

**Tasks**

- [ ] **Code:** Complete GPU-Puzzles.
- [ ] **Code:** Implement fused softmax and matrix multiplication in Triton; benchmark against PyTorch.
- [ ] **Watch:** Watch at least six GPU MODE lectures covering profiling, CUDA basics, Triton and FlashAttention.
- [ ] **Read:** Use Keshav's three-pass reading method and write a one-page note on one paper each week.
- [ ] **Project:** Reproduce a recent paper end to end and publish the repository and a short blog post.
- [ ] **Project:** Establish a routine of solving three Deep-ML or LeetGPU problems per week.

**Resources**

- [GPU MODE lectures](https://github.com/gpu-mode/lectures)
- [Triton tutorials](https://triton-lang.org/main/getting-started/tutorials/index.html)
- [GPU-Puzzles (Sasha Rush)](https://github.com/srush/GPU-Puzzles)
- [LeetGPU](https://leetgpu.com)
- [How to Read a Paper (S. Keshav)](https://web.stanford.edu/class/ee384m/Handouts/HowtoReadPaper.pdf)
- [A Mathematical Framework for Transformer Circuits](https://transformer-circuits.pub/2021/framework/index.html)

**Completion criterion:** Find a bottleneck with a profiler, address it at the kernel level and translate a new paper into code within a few days.

## Architectural Building Blocks

Many architectures recombine the same components. For each component, understand the problem it solves and where it appears.

| Component | Purpose | Examples | Phases |
| --- | --- | --- | --- |
| Residual connections | Preserve gradient flow by learning a correction to the input. | ResNet, Transformer, U-Net, DiT | 4, 5 |
| Normalization | Control activation scale and stabilize training. | BatchNorm, LayerNorm, RMSNorm | 3, 5 |
| Attention | Learn which parts of the input to use. | Transformer, ViT, CLIP, DiT, mTAN | 5, 6 |
| Gating | Control information flow through multiplicative gates. | LSTM, GRU, GRU-D, SwiGLU | 5, 6 |
| Convolution and weight sharing | Encode locality and translation equivariance with fewer parameters. | CNN, U-Net, temporal CNN | 4 |
| Message passing | Use graph structure by aggregating information from neighbors. | GCN, GAT, GIN, molecular models | 11 |
| Encoder–decoder and latent spaces | Encode data into a compact representation and decode from it. | Seq2seq, VAE, U-Net, latent diffusion | 5, 9 |
| Embeddings and tokenization | Represent discrete inputs as continuous vectors. | word2vec, BPE, ViT patches, ICD and medication codes | 5 |
| Positional encoding | Provide order information to permutation-insensitive architectures. | Sinusoidal encoding, RoPE, time-delta features | 5, 6 |
| Mixture of Experts | Increase parameter capacity while limiting active computation per token. | Switch Transformer, Mixtral, DeepSeek | 7 |
| State-space models | Model long sequences with linear sequence-length cost. | S4, Mamba | 7, 6 |
| Contrastive objectives | Bring similar examples together and separate dissimilar examples. | SimCLR, MoCo, CLIP, InfoNCE | 10 |
| Denoising and score objectives | Learn data structure by predicting clean information from corrupted input. | DDPM, flow matching, MAE, BERT | 9, 10 |
| Teacher–student methods | Use one model to provide targets for another. | Distillation, DINO, BYOL, target networks | 8, 10 |
| Actor–critic | Separate action selection from value estimation. | A2C, PPO, RLHF | 14 |

## Common Pitfalls

- **Splitting samples instead of patients:** keep records from the same patient, or institution when appropriate, together to prevent leakage.
- **Temporal leakage:** check feature timestamps and exclude information unavailable at prediction time, such as later lab results or discharge codes.
- **Repeated test-set inspection:** select models and hyperparameters on validation data; reserve the test set for the final evaluation.
- **Weak baselines:** start with logistic regression and XGBoost and justify additional model complexity through meaningful improvements.
- **Reporting only accuracy or ROC-AUC:** also examine PR-AUC, calibration and subgroup performance, especially with imbalanced clinical data.
- **Using one random seed:** run at least 3–5 seeds and report the mean and standard deviation.
- **Confusing correlation with treatment effects:** state causal assumptions explicitly when analyzing observational data.
- **Trusting library defaults blindly:** verify loss reduction, padding, normalization and tokenizer behavior with small examples.
- **Expecting exact paper numbers immediately:** reproduce qualitative behavior, loss curves and ablation trends first; document scale and implementation differences.

## Resource Library

The following references are taken from the supplied roadmap. Phase-specific resources appear above; this library collects recurring references.

### Books

- [Understanding Deep Learning — Simon Prince (2023)](https://udlbook.github.io/udlbook/)
- [Deep Learning: Foundations and Concepts — Bishop & Bishop (2024)](https://www.bishopbook.com/)
- [Dive into Deep Learning — Zhang et al.](https://d2l.ai/)
- [Deep Learning — Goodfellow, Bengio, Courville (2016)](https://www.deeplearningbook.org/)
- [Mathematics for Machine Learning — Deisenroth et al.](https://mml-book.github.io/)
- [Probabilistic Machine Learning 1 & 2 — Kevin Murphy](https://probml.github.io/pml-book/)
- [The Little Book of Deep Learning — François Fleuret](https://fleuret.org/francois/lbdl.html)
- [Build a Large Language Model (From Scratch) — Raschka](https://github.com/rasbt/LLMs-from-scratch)
- [Reinforcement Learning: An Introduction — Sutton & Barto](http://incompleteideas.net/book/the-book-2nd.html)
- [AI Engineering / Designing ML Systems — Chip Huyen](https://huyenchip.com/books/)
- [Causal Inference: What If — Hernán & Robins](https://miguelhernan.org/whatifbook)
- [Interpretable Machine Learning — Christoph Molnar](https://christophm.github.io/interpretable-ml-book/)
- [Fairness and Machine Learning — Barocas, Hardt, Narayanan](https://fairmlbook.org/)
- [Graph Representation Learning — William Hamilton](https://www.cs.mcgill.ca/~wlh/grl_book/)
- [Forecasting: Principles and Practice — Hyndman & Athanasopoulos](https://otexts.com/fpp3/)

### Courses

- [Neural Networks: Zero to Hero — Karpathy](https://karpathy.ai/zero-to-hero.html)
- [Stanford CS231n](https://cs231n.stanford.edu/)
- [Stanford CS224n](https://web.stanford.edu/class/cs224n/)
- [Stanford CS336](https://cs336.stanford.edu/)
- [MIT 6.S184](https://diffusion.csail.mit.edu/2026/)
- [Berkeley CS285](https://rail.eecs.berkeley.edu/deeprlcourse/)
- [CMU 11-785 Introduction to Deep Learning](https://deeplearning.cs.cmu.edu/)
- [fast.ai Practical Deep Learning](https://course.fast.ai/)
- [MIT 6.S191 Introduction to Deep Learning](https://introtodeeplearning.com/)

### Blogs and Explanatory Websites

- [Lilian Weng](https://lilianweng.github.io/)
- [Distill (Archive)](https://distill.pub/)
- [Chris Olah](https://colah.github.io/)
- [Jay Alammar](https://jalammar.github.io/)
- [Ahead of AI — Sebastian Raschka](https://magazine.sebastianraschka.com/)
- [Andrej Karpathy blog](https://karpathy.github.io/)

### Practice and Code

- [Deep-ML](https://www.deep-ml.com/)
- [Tensor-Puzzles](https://github.com/srush/Tensor-Puzzles)
- [GPU-Puzzles](https://github.com/srush/GPU-Puzzles)
- [LeetGPU](https://leetgpu.com)
- [Kaggle](https://www.kaggle.com/)
- [PyTorch Tutorials](https://docs.pytorch.org/tutorials/)

### Following Research

- [Hugging Face Papers](https://huggingface.co/papers)
- [arXiv cs.LG / cs.CL / cs.CV](https://arxiv.org/list/cs.LG/recent)
- [alphaXiv](https://www.alphaxiv.org/)
- [Connected Papers](https://www.connectedpapers.com/)
- [Semantic Scholar](https://www.semanticscholar.org/)

### YouTube

- [3Blue1Brown](https://www.youtube.com/@3blue1brown)
- [Andrej Karpathy](https://www.youtube.com/@AndrejKarpathy)
- [Stanford Online](https://www.youtube.com/@stanfordonline)
- [Umar Jamil](https://www.youtube.com/@umarjamilai)
- [Yannic Kilcher](https://www.youtube.com/@YannicKilcher)
- [GPU MODE](https://www.youtube.com/@GPUMODE)

## Implementations

No implementations have been added yet. Each completed implementation will be listed here with its phase, code link, run instructions, results and lessons learned. Setup and dependency instructions will be added with the first implementation.

## Repository Workflow

For every implementation:

1. Study the concept and derive the relevant mathematics.
2. Write clear, readable code from scratch.
3. Check the implementation with appropriate examples, gradient checks or reference comparisons.
4. Record experiments, results, mistakes and lessons learned.
5. Update the relevant task and paper checkboxes and add the implementation link to this README.
6. Commit the code and documentation together and push to GitHub.

All repository content and commit messages will remain in English. Turkish training corpora in the language-model exercises are part of the roadmap's data choices.

## License

This project is licensed under the [MIT License](LICENSE).
