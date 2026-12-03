# Notes on Modern Transformer Mechanisms (2017-2023)

## 1. Scaled Dot-Product Attention (Vaswani et al., 2017)
Transformers replace recurrence with self-attention. Given queries $Q$, keys $K$ of dimension $d_k$, and values $V$, attention weights are computed as:
Attention(Q, K, V) = softmax((Q K^T) / sqrt(d_k)) V.
Dividing by sqrt(d_k) prevents large dot products from pushing the softmax function into regions with extremely small gradients. Multi-head attention projects Q, K, and V into `h` subspaces in parallel so the model can attend to different representation subspaces simultaneously.

## 2. Rotary Position Embedding - RoPE (Su et al., 2021)
Unlike absolute sinusoidal embeddings added at the input layer, RoPE encodes relative token positions by rotating query and key vectors in 2D subspaces using position-dependent angles. Because the dot product between rotated vectors depends only on their relative offset (m - n), RoPE preserves relative distance decay and generalizes more smoothly to longer sequence lengths than fixed learned positional embeddings.

## 3. Low-Rank Adaptation - LoRA (Hu et al., 2021)
Fine-tuning all parameters of large language models is memory-intensive. LoRA freezes the pretrained weight matrix W_0 (size d x k) and injects a trainable low-rank decomposition Delta_W = B * A, where B is d x r, A is r x k, and rank r << min(d, k). During inference, B * A can be merged directly into W_0, introducing zero additional inference latency while reducing trainable parameter memory by orders of magnitude.

## 4. Retrieval-Augmented Generation - RAG (Lewis et al., 2020)
RAG combines a parametric generator (LLM) with a non-parametric dense retrieval index over external documents. Hybrid RAG systems often fuse dense semantic embeddings with sparse lexical scoring (such as BM25) using Reciprocal Rank Fusion (RRF) so that both conceptual phrasing and exact acronyms like `RoPE`, `LoRA`, or `d_k` are retrieved reliably.
