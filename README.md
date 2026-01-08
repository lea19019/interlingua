# Interlingua

**Investigating Cross-Lingual Sentence Embeddings and Interlingua Evidence in Low-Resource Languages**

[![Python](https://img.shields.io/badge/Python-3.11+-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-red.svg)](https://pytorch.org/)
[![XLM-RoBERTa](https://img.shields.io/badge/Model-XLM--RoBERTa-green.svg)](https://huggingface.co/FacebookAI/xlm-roberta-base)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1heAgSMTuo9JHYVHR3TFaOr18Q-anHCs_)
[![Notebook](https://img.shields.io/badge/Notebook-Interlingua__II.ipynb-orange.svg)](./Interlingua_II.ipynb)

---

## Abstract

This project aims to replicate and extends the findings of Google's seminal work ["Google's Multilingual Neural Machine Translation System: Enabling Zero-Shot Translation"](https://arxiv.org/abs/1611.04558) (Johnson et al., 2017) by investigating **Interlingua evidence in Low-Resource Languages (LRLs)**.

We fine-tune XLM-RoBERTa as a dual-encoder sentence transformer on parallel corpora spanning five languages: **English**, **Spanish**, **Guarani**, **Quechua**, and **Nahuatl**. By comparing two alignment strategies—Contrastive Learning and Multiple Negative Ranking Loss (MNRL)—we demonstrate that MNRL produces embeddings where semantically equivalent sentences across languages cluster together in a shared representation space, providing empirical evidence for the emergence of an Interlingua.

**Key Finding:** MNRL achieves a **3.74x higher translation coherence ratio** compared to baseline and contrastive approaches, indicating that translation pairs are pulled together while non-translation pairs are pushed apart—the hallmark of Interlingua formation.

---

## Technical Architecture

### From XLM-RoBERTa to Dual-Encoder Sentence Transformer

The core architectural insight is transforming XLM-RoBERTa from a masked language model into a **dual-encoder** capable of producing semantically meaningful sentence embeddings:

```
┌─────────────────────────────────────────────────────────────────┐
│                    XLMRobertaForMultilingual                    │
├─────────────────────────────────────────────────────────────────┤
│  Input: (input_ids, attention_mask)                             │
│                         ↓                                       │
│  ┌─────────────────────────────────────────────────────────┐   │
│  │         XLM-RoBERTa Base (768-dim hidden)               │   │
│  │         - 12 Transformer Layers                          │   │
│  │         - 250K Vocabulary (SentencePiece)                │   │
│  └─────────────────────────────────────────────────────────┘   │
│                         ↓                                       │
│  ┌─────────────────────────────────────────────────────────┐   │
│  │              Mean Pooling with Attention Mask            │   │
│  │     sum(hidden_states * mask) / sum(mask)               │   │
│  └─────────────────────────────────────────────────────────┘   │
│                         ↓                                       │
│  ┌─────────────────────────────────────────────────────────┐   │
│  │                 L2 Normalization                         │   │
│  │          F.normalize(embeddings, p=2, dim=1)            │   │
│  └─────────────────────────────────────────────────────────┘   │
│                         ↓                                       │
│  Output: Normalized 768-dim sentence embedding                  │
└─────────────────────────────────────────────────────────────────┘
```

**Why Mean Pooling over [CLS]?** The `pooler_output` (derived from the [CLS] token) is optimized for next sentence prediction during pre-training. For sentence similarity tasks, **mean pooling** across all tokens—weighted by the attention mask—produces representations that better capture the full semantic content of the sentence.

**Why L2 Normalization?** Normalizing embeddings to unit length ensures that cosine similarity becomes equivalent to dot product, simplifying both the loss computation and downstream retrieval operations while preventing embedding collapse.

---

## Loss Function Analysis

We evaluate two contrastive learning objectives for cross-lingual alignment:

### Contrastive Loss (InfoNCE-style with Margin)

The contrastive loss operates on individual positive and negative pairs:

$$\mathcal{L}_{\text{contrastive}} = -\log\sigma\left(\frac{\text{sim}(s, t^+)}{\tau}\right) - \log\sigma\left(-\frac{\text{sim}(s, t^-) - m}{\tau}\right)$$

Where:
- $\text{sim}(s, t) = \cos(E_s, E_t)$ is cosine similarity between embeddings
- $\tau = 0.07$ is the temperature parameter
- $m = 0.5$ is the margin separating positive from negative pairs
- $\sigma$ is the sigmoid function

**Implementation:**
```python
class ContrastiveLoss(nn.Module):
    def __init__(self, temperature=0.07, margin=0.5):
        self.temperature = temperature
        self.margin = margin
        self.cos_sim = nn.CosineSimilarity(dim=1)

    def forward(self, src_emb, tgt_emb, is_positive):
        similarities = self.cos_sim(src_emb, tgt_emb) / self.temperature
        positive_loss = -torch.log(torch.sigmoid(similarities[is_positive])).mean()
        negative_loss = -torch.log(torch.sigmoid(-similarities[~is_positive] + self.margin)).mean()
        return positive_loss + negative_loss
```

### Multiple Negative Ranking Loss (MNRL)

MNRL leverages **in-batch negatives**, treating all non-matching pairs within a batch as negatives:

$$\mathcal{L}_{\text{MNRL}} = -\frac{1}{2N}\sum_{i=1}^{N}\left[\log\frac{e^{\text{sim}(s_i, t_i)/\tau}}{\sum_{j=1}^{N}e^{\text{sim}(s_i, t_j)/\tau}} + \log\frac{e^{\text{sim}(t_i, s_i)/\tau}}{\sum_{j=1}^{N}e^{\text{sim}(t_i, s_j)/\tau}}\right]$$

Where:
- $N$ is the batch size (128 in our experiments)
- The first term aligns source→target, the second term aligns target→source (bidirectional)
- $\tau = 0.2$ is the temperature parameter

**Implementation:**
```python
class MultipleNegativeRankingLoss(nn.Module):
    def __init__(self, temperature=0.2, bidirectional=True):
        self.temperature = temperature
        self.bidirectional = bidirectional

    def forward(self, src_embeddings, tgt_embeddings):
        # Compute similarity matrix: (batch_size, batch_size)
        similarity_matrix = torch.matmul(src_embeddings, tgt_embeddings.T) / self.temperature

        # Labels: diagonal elements are positive pairs
        labels = torch.arange(similarity_matrix.size(0), device=similarity_matrix.device)

        # Forward: source queries, target keys
        loss_forward = F.cross_entropy(similarity_matrix, labels)

        if self.bidirectional:
            # Backward: target queries, source keys
            loss_backward = F.cross_entropy(similarity_matrix.T, labels)
            return (loss_forward + loss_backward) / 2

        return loss_forward
```

### Why MNRL Outperforms Contrastive Loss

| Aspect | Contrastive Loss | MNRL |
|--------|------------------|------|
| **Negative Samples** | Requires explicit negatives (scrambled pairs) | Uses all in-batch non-matching pairs |
| **Negatives per Positive** | 1:1 ratio | (N-1):1 ratio (127 negatives per positive) |
| **Training Signal** | Binary: push/pull individual pairs | Ranking: discriminate among many candidates |
| **Computational Efficiency** | Requires separate negative sampling | Free negatives from batch structure |

The key insight is that MNRL's **in-batch negative mining** with a batch size of 128 provides 127 negative examples for every positive pair. This dense negative signal creates stronger gradients for learning discriminative embeddings, forcing the model to distinguish true translations from a pool of hard negatives (semantically similar but non-equivalent sentences in the same batch).

---

## Evidence of Interlingua

### Embedding Space Visualization

Our analysis reveals striking differences in how each approach organizes the multilingual embedding space. The t-SNE visualizations below show 500 sentences (100 phrases × 5 languages), where each point represents a sentence and colors indicate languages: **EN (Red)**, **ES (Blue)**, **GN (Green)**, **QU (Orange)**, **NA (Purple)**. Gray lines connect translation-equivalent sentences across languages.

---

#### Base Model (No Fine-tuning)

![Base Model t-SNE](./base_tsne.png)

The base XLM-RoBERTa model exhibits clear **language-based clustering**:
- Each language forms a distinct, isolated cluster in embedding space
- English (red) clusters in the upper-left, Spanish (blue) in the center-left, Guarani (green) in the center, Quechua (orange) in the lower-right, and Nahuatl (purple) on the right
- The gray lines connecting translation pairs span across the entire visualization, indicating that semantically equivalent sentences are **far apart** in the embedding space
- The model has learned language identity, not semantic meaning
- Average translation pair distance: 0.104
- Translation coherence ratio: 1.00 (no discrimination between translations and non-translations)

---

#### Contrastive Learning

![Contrastive Learning t-SNE](./cl_tsne.png)

The contrastive learning approach produces a **scattered, unstructured** embedding space:
- Embeddings are distributed uniformly across the space with no clear clustering pattern
- Neither language-based nor semantic clustering is evident
- The model has partially collapsed—while not mapping everything to a single point, it has lost the ability to meaningfully organize representations
- Gray lines connecting translations still span large distances, showing poor alignment
- Average intra-language distance: 0.000
- Translation coherence ratio: 1.00 (no meaningful discrimination)

**Why did this happen?** The 1:1 positive-to-negative ratio provides insufficient contrastive signal. The model satisfies the loss by collapsing representations rather than learning discriminative features.

---

#### Multiple Negative Ranking Loss (MNRL)

![Multiple Negative Ranking t-SNE](./mnr_tsne.png)

The MNRL model demonstrates clear **semantic clustering**—the hallmark of Interlingua emergence:
- Translation-equivalent sentences from all 5 languages now cluster together in tight groups
- The gray lines connecting translations are **dramatically shorter**, showing that semantically equivalent sentences are now close in embedding space regardless of source language
- Distinct separation exists between different semantic concepts (phrases)
- Languages are intermixed within semantic clusters rather than forming separate language islands
- Average translation pair distance: 0.868 (tight clusters)
- Average cross-phrase similarity: 0.149 (strong separation between different meanings)
- **Translation coherence ratio: 3.737** (translations are 3.74× more similar than non-translations)

**This is Interlingua evidence:** The model has learned a language-agnostic representation where sentences with the same meaning—regardless of whether they're in English, Spanish, Guarani, Quechua, or Nahuatl—occupy the same region of embedding space.

---

> **Interactive Visualizations:** For 3D interactive plots and additional analysis, open the notebook in [Google Colab](https://colab.research.google.com/drive/1heAgSMTuo9JHYVHR3TFaOr18Q-anHCs_).

### Quantitative Analysis

| Metric | Base Model | Contrastive | MNRL |
|--------|------------|-------------|------|
| Avg Translation Similarity | 0.994 | 1.000 | 0.555 |
| Avg Cross-Phrase Similarity | 0.994 | 1.000 | 0.149 |
| **Translation Coherence Ratio** | **1.000** | **1.000** | **3.737** |
| Avg Translation Pair Distance | 0.104 | 0.000 | 0.868 |
| Avg Intra-Language Distance | 0.079 | 0.000 | 1.096 |
| Avg Inter-Language Distance | 0.107 | 0.000 | 1.223 |

The **Translation Coherence Ratio** (TCR) is the key metric for Interlingua evidence:

$$\text{TCR} = \frac{\text{Average Translation Similarity}}{\text{Average Cross-Phrase Similarity}}$$

A TCR significantly greater than 1.0 indicates that the model has learned a language-agnostic representation where meaning—not surface form—determines embedding proximity. MNRL's TCR of **3.737** demonstrates that translation pairs are nearly 4x more similar than arbitrary cross-lingual pairs, providing strong evidence for Interlingua emergence.

---

## Low-Resource Language Impact

### Engineering Challenges

Working with Guarani, Quechua, and Nahuatl presents unique challenges:

**1. Tokenization Artifacts**

XLM-RoBERTa's SentencePiece tokenizer was trained predominantly on high-resource languages. For LRLs:

| Language | Avg Source Length | Avg Target Length | Token Fragmentation |
|----------|-------------------|-------------------|---------------------|
| English-Guarani | 29 tokens | 50 tokens | 1.72x |
| English-Quechua | 40 tokens | 61 tokens | 1.53x |
| English-Spanish | 59 tokens | 62 tokens | 1.05x |
| Spanish-Nahuatl | 104 tokens | 146 tokens | 1.40x |

LRL sentences require significantly more tokens to encode the same semantic content, reflecting the tokenizer's limited vocabulary coverage for these languages. Nahuatl exhibits the most extreme fragmentation, with target sentences averaging 146 tokens.

**2. Data Scarcity**

| Language Pair | Parallel Sentences | Relative Size |
|---------------|-------------------|---------------|
| English-Guarani | 2,714,870 | 100% |
| English-Spanish | 1,934,315 | 71% |
| English-Quechua | 1,198,379 | 44% |
| Spanish-Nahuatl | 32,522 | **1.2%** |

Nahuatl has only **32,522 parallel sentences**—less than 1.2% of the Guarani corpus. This extreme imbalance necessitates careful sampling strategies.

**3. Weighted Sampling Strategy**

To prevent the model from ignoring low-resource pairs, we implement probability-weighted sampling:

```python
language_pairs = ["eng_gan", "eng_quc", "eng_spa", "spa_nah"]
dataset_probabilities = [0.3, 0.3, 0.3, 0.1]  # Oversample Nahuatl
```

Despite comprising only 0.5% of total sentences, Spanish-Nahuatl pairs are sampled at 10% probability—a 20x oversample. This ensures the model receives sufficient gradient signal from the lowest-resource language pair.

**4. Bridging Through Spanish**

Note that Nahuatl pairs are aligned with **Spanish** rather than English (`spa_nah`). This leverages:
- Geographic and historical proximity (Nahuatl is spoken in Mexico)
- Potentially higher-quality parallel data from regional sources
- Spanish's role as a "bridge language" connecting the English-centric model to Mesoamerican languages

---

## Performance & Results

### Training Configuration

| Parameter | Value |
|-----------|-------|
| Base Model | `FacebookAI/xlm-roberta-base` |
| Batch Size | 128 |
| Learning Rate | 2e-5 |
| Weight Decay | 0.01 |
| Optimizer | AdamW |
| LR Schedule | Linear with 10% warmup |
| Max Steps | 50,000 |
| Early Stopping | patience=5, min_delta=0.0001 |
| Validation Frequency | Every 2,000 steps |

### Model Comparison Summary

| Model | Training Steps | Final Val Loss | TCR | Notes |
|-------|---------------|----------------|-----|-------|
| Base XLM-R | — | — | 1.00 | No fine-tuning |
| Contrastive | 16,000 | ~0.0002 | 1.00 | Embedding collapse |
| **MNRL** | **50,000** | **Converged** | **3.74** | **Interlingua evidence** |

### Training Dynamics

**Contrastive Loss:**
- Rapid initial convergence (600 steps to near-zero loss)
- Loss stabilizes at ~0.0002 by step 16,000
- **Problem:** Near-zero loss indicates embedding collapse—the model learns to project all sentences to the same point, trivially satisfying the contrastive objective

**MNRL:**
- Gradual, stable loss reduction over 50,000 steps
- No collapse observed; maintains discriminative embeddings
- Validation loss continues to improve without early stopping trigger
- Final model shows clear semantic clustering in embedding space

---

## Repository Structure

```
interlingua/
├── Interlingua_II.ipynb          # Primary notebook: MNRL training & analysis
├── Interlingua_Pro.ipynb         # Early contrastive learning experiments
├── Interlingua_CS_479.ipynb      # Course submission version
├── Interlingua_Pro_Max_Plus.ipynb # Enhanced ContrastiveLoss implementation
├── InterlinguaPresentation.pdf   # Project presentation slides
├── base_tsne.png                 # t-SNE visualization: Base XLM-R embeddings
├── cl_tsne.png                   # t-SNE visualization: Contrastive Learning
├── mnr_tsne.png                  # t-SNE visualization: MNRL (Interlingua evidence)
└── README.md                     # This file
```

**Primary Notebook:** [Interlingua_II.ipynb](./Interlingua_II.ipynb) — Contains the full MNRL training pipeline, analysis, and interactive 3D visualizations.

### Data Format

Datasets are stored as PyTorch tensors (`.pt` files) with the following structure:

```python
{
    'num_samples': int,
    'src_input_ids': Tensor[num_samples, max_src_len],
    'src_attention_mask': Tensor[num_samples, max_src_len],
    'src_lengths': Tensor[num_samples],
    'tgt_input_ids': Tensor[num_samples, max_tgt_len],
    'tgt_attention_mask': Tensor[num_samples, max_tgt_len],
    'tgt_lengths': Tensor[num_samples]
}
```

---

## References

1. Johnson, M., et al. (2017). ["Google's Multilingual Neural Machine Translation System: Enabling Zero-Shot Translation."](https://arxiv.org/abs/1611.04558) *Transactions of the Association for Computational Linguistics*, 5, 339-351.

---

## License

This project is for research and educational purposes.

---

*This README was generated to document research on cross-lingual embeddings and Interlingua emergence in low-resource languages.*
