#!/bin/bash

# This script launches the Gradio web UI for the live demo.

CONDA_ENV_NAME="faithfulness_eval"

echo "=========================================="
echo "  Launching Faithfulness Evaluation Demo  "
echo "=========================================="
echo ""
echo "This will start a local web server."
echo "Once you see 'Running on local URL:', open that link in your browser."
echo "To stop the server, press CTRL+C in this terminal."
echo ""

conda run --no-capture-output -n "$CONDA_ENV_NAME" python src/demo.py

