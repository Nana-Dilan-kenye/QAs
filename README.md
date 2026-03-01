# Question Answering System (QAS)

A comprehensive question answering platform combining extractive and abstractive approaches for accurate and flexible answer generation.

## Overview

This project develops an advanced **Question Answering System** integrating both extractive and abstractive QA methodologies on the SQuAD dataset. The system leverages BERT for high-fidelity extraction and Seq2Seq with Bahdanau attention for paraphrasing and synthesis, enabling robust handling of diverse question types.

**Dataset**: SQuAD v1.1 (Stanford Question Answering Dataset) with optimized preprocessing pipeline.

## Key Accomplishments

- **Dual QA Architecture**: Implemented complementary extractive (BERT-based) and abstractive (Seq2Seq) models for comprehensive answer coverage
- **Bahdanau Attention Mechanism**: Integrated additive attention for context-aware token generation and interpretable alignment
- **BERT Extractive QA**: Fine-tuned pretrained BERT with dual span prediction heads for token-level answer extraction
- **Seq2Seq Abstractive QA**: Bidirectional encoder-GRU with decoder and attention for paraphrasing and synthesized answers
- **Advanced Features**:
  - Multi-hop reasoning: chaining sub-questions across passages
  - Answer verification: cosine-similarity factual consistency checks
  - Conversational QA: pronoun resolution with context history tracking
- **Comprehensive Evaluation**: F1 score, Exact Match (EM), and BLEU metrics with cross-model comparison
- **Large-Scale Dataset**: Processed 700+ training and 100+ validation samples from SQuAD with robust error handling

## Architecture

```
Question + Context
     ↓
     ├─→ [BERT Encoder] ──→ (Start, End Token Positions) ──→ Extractive Answer
     │                        (Faithful to source text)
     │
     └─→ [BiGRU Encoder] ──→ [Bahdanau Attention] ──→ 
                                   ↓
                            [GRU Decoder] ──→ Abstractive Answer
                             (Generated text)
```

### Components

1. **BERT Extractive QA**
   - Frozen pretrained BERT (bert-base-uncased, 110M parameters)
   - Span prediction: dual linear heads for start and end positions
   - Post-processing: answer extraction and confidence scoring

2. **Seq2Seq Abstractive QA**
   - **Encoder**: Bidirectional GRU processing concatenated [question + context]
   - **Attention**: Bahdanau mechanism for context alignment
   - **Decoder**: Unidirectional GRU with teacher forcing during training
   - Token-level generation with vocabulary control

3. **Answer Processing**
   - Character-to-token position mapping
   - Answer span validation and normalization
   - Confidence aggregation across models

4. **Advanced Reasoning**
   - Multi-hop chaining for complex questions
   - Verification layer for factual consistency
   - Conversational context tracking

## Dataset

- **Name**: SQuAD v1.1 (Stanford Question Answering Dataset)
- **Training Set**: 700+ examples from 100K+ questions
- **Validation Set**: 100+ examples
- **Format**: Context paragraphs with question-answer pairs
- **Answer Type**: Extractive spans from context
- **Vocabulary**: ~15K tokens after preprocessing

Full SQuAD contains 100K+ question-answer pairs over Wikipedia articles with multiple annotated answers per question.

## Technology Stack

- **Framework**: PyTorch
- **Pretrained Models**: Hugging Face Transformers (BERT)
- **Architecture**: LSTM/GRU-based Seq2Seq with Bahdanau attention
- **Evaluation**: NLTK, Scikit-learn
- **Utilities**: NLTK tokenization, Pandas data handling
- **Visualization**: Matplotlib, Seaborn

## Usage

1. **Setup environment**:
   ```bash
   pip install torch transformers datasets nltk scikit-learn matplotlib seaborn pandas numpy
   ```

2. **Run notebook**:
   ```bash
   jupyter notebook question_answer.ipynb
   ```

3. **Execution sequence**:
   - Install dependencies and import libraries
   - Load and preprocess SQuAD data
   - Build BERT extractive QA model
   - Build Seq2Seq abstractive QA model
   - Train both models with validation
   - Evaluate using F1, EM, BLEU metrics
   - Demonstrate advanced features (multi-hop, verification, conversational)
   - Generate visualizations and comparative analysis

## Model Configuration

### BERT Extractive Model
- **Base Model**: bert-base-uncased
- **Max Sequence Length**: 384 tokens
- **Batch Size**: 32
- **Learning Rate**: 2e-5
- **Epochs**: 3
- **Optimizer**: Adam
- **Warmup**: Linear schedule

### Seq2Seq Abstractive Model
- **Encoder**: Bidirectional GRU, hidden_dim=256
- **Decoder**: Unidirectional GRU, hidden_dim=256
- **Embedding Dimension**: 128
- **Attention Dimension**: 256
- **Batch Size**: 32
- **Learning Rate**: 0.001
- **Epochs**: 50
- **Dropout**: 0.3
- **Teacher Forcing**: 1.0 during training

## Results & Analysis

### Evaluation Metrics
- **Quantitative**: F1 score, Exact Match (EM), BLEU scores
- **Qualitative**: Answer quality assessment, error case analysis
- **Comparison**: Extractive vs. Abstractive performance trade-offs

### Key Findings
- Extractive QA: High precision, faithful to source text, limited generalization
- Abstractive QA: Flexible paraphrasing, risk of hallucination under limited data
- Ensemble approach: Combines strengths of both methods
- Attention mechanisms: Enable interpretable answer generation
- Advanced features: Multi-hop reasoning and verification improve answer reliability



## Implementation Highlights

- **Robust SQuAD Preprocessing**: Handles character-to-token mapping, answer position validation, and edge cases
- **Modular Model Design**: Easily swap attention mechanisms, encoder architectures, or decoder strategies
- **Multi-Task Learning Potential**: Unified pipeline for extractive and abstractive outputs
- **Answer Verification System**: Cosine-similarity based factual consistency validation
- **Conversational Context**: Pronoun resolution with history tracking for follow-up questions
- **Comprehensive Logging**: Detailed training metrics, validation curves, and error analysis

## Advanced Features

### 1. Multi-Hop Reasoning
- Chains sub-questions across multiple passages
- Aggregates partial answers into final response
- Useful for complex questions requiring multiple reasoning steps

### 2. Answer Verification
- Validates consistency between question and answer
- Uses cosine similarity in embedding space
- Filters low-confidence predictions

### 3. Conversational QA
- Tracks dialogue history and context
- Resolves pronouns in follow-up questions
- Maintains conversation state across turns

### 4. Attention Visualization
- Heatmaps showing decoder attention to context tokens
- Interpretable model behavior analysis
- Debugging alignment issues

## Evaluation Framework

### Metrics Implemented
1. **F1 Score** (Primary)
   - Token-level F1 between predicted and gold answers
   - Harmonic mean of precision and recall
   - Sensitive to partial matches

2. **Exact Match (EM)**
   - Binary metric: correct if exact string match
   - Stricter evaluation criterion
   - Standard for extractive QA

3. **BLEU Score**
   - N-gram overlap metric (1-gram to 4-gram)
   - Useful for abstractive output evaluation
   - Shows linguistic diversity

## Performance Targets

- **F1 Score**: > 70% on validation set
- **Exact Match**: > 50% on validation set
- **Training Efficiency**: 20-50 minutes on CPU, 5-10 minutes on GPU
- **Inference Speed**: < 100ms per question

## References

- Rajpurkar et al., "SQuAD: 100,000+ Questions for Machine Reading Comprehension of Text" (2016)
- Devlin et al., "BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding" (2019)
- Bahdanau et al., "Neural Machine Translation by Jointly Learning to Align and Translate" (2014)
- Papineni et al., "BLEU: a Method for Automatic Evaluation of Machine Translation" (2002)

## Future Improvements

1. **Dataset Expansion**: Use full SQuAD or other QA datasets (NaturalQuestions, TriviaQA)
2. **Model Enhancements**: Implement Transformer-based decoder, multi-head attention variants
3. **Answer Generation**: Add copy mechanism, diversity penalties for abstractive QA
4. **Reasoning Improvements**: Implement explicit multi-hop planning, reasoning chains
5. **Cross-Lingual**: Extend to multilingual QA using mBERT or mT5
6. **Domain Adaptation**: Fine-tune on domain-specific QA tasks
7. **Real-time Inference**: Optimize for deployment with quantization and pruning
8. **Interactive Features**: Build user interface for interactive QA demonstrations
