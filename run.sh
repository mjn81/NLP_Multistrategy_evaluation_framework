#!/bin/bash

# --- Strict Mode ---
set -e
set -u
set -o pipefail

# --- Configuration ---
CONDA_ENV_NAME="faithfulness_eval"
PYTHON_VERSION="3.9"
REQUIREMENTS_FILE="requirements.txt"
SETUP_STATUS_FILE=".setupstatus" # Acts as a lock file for installed versions
SPACY_MODEL="en_core_web_lg"

# --- Colors for Output ---
GREEN='\033[0;32m'
RED='\033[0;31m'
BLUE='\033[0;34m'
YELLOW='\033[1;33m'
NC='\033[0m'

# --- Helper Functions ---
print_header() { echo -e "\n${BLUE}>>> $1${NC}"; }
print_success() { echo -e "${GREEN}[SUCCESS]${NC} $1"; }
print_info() { echo -e "[INFO] $1"; }
print_error() { echo -e "${RED}[ERROR]${NC} $1"; exit 1; }

# --- Main Script Logic ---
echo "============================================================"
echo "      Multi-Strategy Faithfulness Evaluation Framework      "
echo "============================================================"

mkdir -p results data src configs notebooks

# Environment Setup
print_header "Setting up Conda Environment: $CONDA_ENV_NAME"

if ! command -v conda &> /dev/null; then
    print_error "Conda not found. Please install Miniconda or Anaconda."
fi
print_info "Conda installation found."

if conda env list | grep -q "^$CONDA_ENV_NAME\s"; then
    print_info "Conda environment '$CONDA_ENV_NAME' already exists."
else
    print_info "Creating Conda environment: $CONDA_ENV_NAME with Python $PYTHON_VERSION"
    conda create -n "$CONDA_ENV_NAME" python="$PYTHON_VERSION" -y
fi
print_success "Environment is ready."

# Install/Update Dependencies
print_header "Checking and Installing Dependencies"

if [ ! -f "$REQUIREMENTS_FILE" ]; then
    print_error "'$REQUIREMENTS_FILE' not found. Cannot proceed without the list of dependencies."
fi

print_info "Installing/updating packages from '$REQUIREMENTS_FILE'..."
conda run -n "$CONDA_ENV_NAME" python -m pip install -r "$REQUIREMENTS_FILE"

# Check for changes using a new freeze file
TEMP_STATUS_FILE=".setupstatus.tmp"
conda run -n "$CONDA_ENV_NAME" python -m pip freeze > "$TEMP_STATUS_FILE"

if [ ! -f "$SETUP_STATUS_FILE" ]; then
    print_info "First time setup. Creating status file."
    mv "$TEMP_STATUS_FILE" "$SETUP_STATUS_FILE"
else
    if diff -q "$SETUP_STATUS_FILE" "$TEMP_STATUS_FILE" >/dev/null; then
        print_info "All packages are up to date."
        rm "$TEMP_STATUS_FILE"
    else
        print_info "Packages have been updated. Updating status file."
        mv "$TEMP_STATUS_FILE" "$SETUP_STATUS_FILE"
    fi
fi

print_info "Checking for spaCy model: $SPACY_MODEL..."
if ! conda run -n "$CONDA_ENV_NAME" python -m spacy info "$SPACY_MODEL" >/dev/null 2>&1; then
    print_info "Downloading spaCy model '$SPACY_MODEL'..."
    conda run -n "$CONDA_ENV_NAME" python -m spacy download "$SPACY_MODEL"
else
    print_info "spaCy model '$SPACY_MODEL' is already installed."
fi

print_success "All dependencies are handled."

# Run Main Evaluation Pipeline
print_header "Executing Main Python Script"

export TOKENIZERS_PARALLELISM=false

if [ ! -f "src/main.py" ]; then
    print_error "'src/main.py' not found. Please ensure the project structure is correct."
fi

if conda run --no-capture-output -n "$CONDA_ENV_NAME" python -u src/main.py; then
    print_success "Python script finished successfully."
else
    print_error "Python script failed. See output above for errors."
fi

# Final Verification
print_header "Verifying Results"
RESULT_FILE_CHECK="results/sumfaith_results.json"
if [ -f "$RESULT_FILE_CHECK" ]; then
    echo "============================================================"
    print_success "Pipeline completed and results file was created!"
    print_info "Results are in: '$RESULT_FILE_CHECK'"
    print_info "To explore the analysis, open the Jupyter Notebook: notebooks/analysis.ipynb"
    echo "============================================================"
else
    print_error "The pipeline finished, but the expected results file ('$RESULT_FILE_CHECK') was NOT found."
fi
