# Multi-Strategy Faithfulness Evaluation Framework

This directory contains the implementation of a multi-strategy framework for evaluating the faithfulness of text summarization systems. The project implements three distinct approaches to faithfulness evaluation and combines them using a meta-ensemble method.

## Overview

The framework evaluates how faithful generated summaries are to their source documents using three complementary approaches:

- **Approach A (QA-Based)**: Uses question-answering models to verify if information in the summary can be answered from the source document
- **Approach B (Fact-Based)**: Employs Named Entity Recognition (NER) and Subject-Verb-Object (SVO) extraction to check factual consistency
- **Approach C (Component-Based)**: Utilizes Natural Language Inference (NLI) and topic drift detection to assess semantic consistency

The framework also includes a **Meta-Ensemble** method that combines all three approaches with optimized weights and temperature-based calibration.

## Project Structure

```
.
├── src/                      # Source code
│   ├── main.py              # Main evaluation pipeline
│   ├── demo.py              # Gradio web interface
│   ├── approach_a.py        # QA-based faithfulness evaluation
│   ├── approach_b.py        # Fact-based evaluation with NER/SVO
│   ├── approach_c.py        # Component-based evaluation with NLI
│   ├── meta_ensemble.py     # Meta-ensemble combining all approaches
│   └── evaluator.py         # Evaluation utilities
├── configs/
│   └── config.yaml          # Configuration parameters
├── data/                    # Dataset storage
│   ├── x_sum/              # XSum faithfulness annotations
│   └── summeval_extracted/ # SummEval dataset
├── notebooks/
│   └── analysis.ipynb      # Results analysis and visualization
├── results/                # Output files and reports
├── requirements.txt        # Python dependencies
├── run.sh                  # Main execution script
└── demo.sh                 # Demo interface launcher
```

## Quick Start

### Prerequisites

- **Conda** (Miniconda or Anaconda)
- **Python 3.9+**
- **CUDA-compatible GPU** (recommended for faster inference)

### Installation and Execution

The project includes an automated setup script that handles all dependencies and environment setup:

```bash
# Run the complete pipeline (this will setup everything and run evaluation)
./run.sh
```

The `run.sh` script will:
1. Create a Conda environment named `faithfulness_eval`
2. Install all required dependencies from `requirements.txt`
3. Download necessary spaCy models
4. Execute the main evaluation pipeline
5. Generate results in `results/sumfaith_results.json`

### Demo Interface

To launch the interactive web demo:

```bash
# After running the main pipeline, launch the demo
./demo.sh
```

This will start a Gradio web interface where you can:
- Input custom documents and summaries
- Get real-time faithfulness scores from all three approaches
- View detailed error reports and assessments

## Datasets

The framework evaluates on three datasets:

1. **SumFaith (XSum annotations)**: Human-annotated faithfulness labels for XSum summaries
2. **SummEval**: Comprehensive evaluation dataset with multiple quality dimensions
3. **CNN/DailyMail**: Additional evaluation on news summarization

Datasets are automatically downloaded and prepared by the main script.

## Configuration

Key parameters can be modified in `configs/config.yaml`:

```yaml
# Model configurations
models:
  qa_model: "google/flan-t5-large"           # Approach A
  ner_model: "en_core_web_lg"                # Approach B
  svo_embedding_model: "all-MiniLM-L6-v2"   # Approach B
  nli_model: "cross-encoder/nli-deberta-v3-base"  # Approach C
  topic_drift_model: "all-MiniLM-L6-v2"     # Approach C

# Evaluation parameters
evaluation:
  sumfaith_sample_size: 900
  cnndm_sample_size: 150
  summeval_sample_size: 200
  svo_similarity_threshold: 0.8
  batch_size: 32

# Meta-ensemble settings
meta_ensemble:
  calibration_method: "temperature"
  grid_search_params:
    weights:
      - [0.4, 0.3, 0.3]
      - [0.5, 0.25, 0.25]
      # ... additional weight combinations
```

## Evaluation Approaches

### Approach A: QA-Based Evaluation
- Generates questions from the summary using question generation models
- Attempts to answer questions using the source document
- Calculates faithfulness based on answer consistency
- **Model**: Google FLAN-T5-Large

### Approach B: Fact-Based Evaluation
- Extracts named entities and SVO triplets from both documents
- Computes semantic similarity between extracted facts
- Identifies missing or hallucinated entities
- **Models**: spaCy NER + Sentence Transformers

### Approach C: Component-Based Evaluation
- Uses Natural Language Inference to check entailment
- Detects topic drift between document and summary
- Combines multiple semantic consistency checks
- **Models**: DeBERTa NLI + MiniLM embeddings

### Meta-Ensemble
- Combines all three approaches with learned weights
- Applies temperature-based calibration
- Performs grid search for optimal weight combinations
- Provides uncertainty estimates

## Results and Analysis

After running the evaluation pipeline:

1. **Results Files**: Generated in `results/` directory
   - `sumfaith_results.json`: Main evaluation results
   - `summeval_results.json`: SummEval benchmark results

2. **Analysis Notebook**: Open `notebooks/analysis.ipynb` to explore:
   - Performance comparisons across approaches
   - Error analysis and case studies
   - Correlation analysis with human judgments
   - Visualization of results

3. **Error Reports**: Detailed error analysis in `results/error_reports/`

## Manual Installation (Alternative)

If you prefer manual setup:

```bash
# Create conda environment
conda create -n faithfulness_eval python=3.9 -y
conda activate faithfulness_eval

# Install dependencies
pip install -r requirements.txt

# Download spaCy model
python -m spacy download en_core_web_lg

# Run evaluation
python src/main.py

# Launch demo
python src/demo.py
```

## Usage Examples

### Programmatic Usage

```python
from approach_a import ApproachA
from approach_b import ApproachB
from approach_c import ApproachC

# Initialize approaches
qa_eval = ApproachA("google/flan-t5-large")
fact_eval = ApproachB("en_core_web_lg", "all-MiniLM-L6-v2")
nli_eval = ApproachC("cross-encoder/nli-deberta-v3-base", 
                     "all-MiniLM-L6-v2", batch_size=32)

# Evaluate faithfulness
document = "Your source document text..."
summary = "Generated summary text..."

score_a = qa_eval.calculate_score(document, summary)
score_b, report_b = fact_eval.calculate_score(document, summary, return_report=True)
score_c = nli_eval.calculate_score(document, summary)

print(f"QA-Based Score: {score_a:.4f}")
print(f"Fact-Based Score: {score_b:.4f}")
print(f"NLI-Based Score: {score_c:.4f}")
```

## Key Features

- **Multi-Modal Evaluation**: Three complementary approaches to faithfulness assessment
- **Automated Setup**: One-script installation and execution
- **Interactive Demo**: Web-based interface for real-time evaluation
- **Comprehensive Analysis**: Jupyter notebook with detailed result exploration
- **Configurable Parameters**: Easy modification of models and evaluation settings
- **Error Reporting**: Detailed analysis of faithfulness failures
- **Meta-Learning**: Ensemble approach with optimized combination weights

## Troubleshooting

### Common Issues

1. **CUDA Out of Memory**: Reduce `batch_size` in `config.yaml`
2. **Model Download Failures**: Check internet connection and try again
3. **spaCy Model Issues**: Run `python -m spacy download en_core_web_lg` manually
4. **Conda Environment Issues**: Ensure Conda is properly installed and in PATH

### Performance Optimization

- Use GPU acceleration when available
- Adjust batch sizes based on available memory
- Consider using smaller models for faster inference (modify `config.yaml`)
