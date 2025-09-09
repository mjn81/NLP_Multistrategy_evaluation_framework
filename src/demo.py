import yaml
import json
import gradio as gr
import time

from approach_a import ApproachA
from approach_b import ApproachB
from approach_c import ApproachC


# Load models once when the script starts to avoid reloading on each click.
print("--- Loading Configuration and Models for Demo ---")
with open("configs/config.yaml", "r") as f:
    config = yaml.safe_load(f)

try:
    approach_a = ApproachA(config["models"]["qa_model"])
    approach_b = ApproachB(
        config["models"]["ner_model"], config["models"]["svo_embedding_model"]
    )
    approach_c = ApproachC(
        config["models"]["nli_model"],
        config["models"]["topic_drift_model"],
        config["evaluation"]["batch_size"],
    )
    print("\n--- All models loaded successfully. Launching GUI. ---")
except Exception as e:
    print(f"--- FATAL ERROR: Could not load models. See error below. ---")
    print(e)
    exit()


def run_evaluation(document, summary, progress=gr.Progress(track_tqdm=True)):
    """
    The main function that is called when the user clicks "Evaluate".
    """
    if not document.strip() or not summary.strip():
        return {"Error": "Document and Summary fields cannot be empty."}, {}, "Error"

    print("--- Received request. Evaluating faithfulness... ---")

    # --- Run Evaluations ---
    progress(0, desc="Running Approach A (QA-Based)...")
    score_a = approach_a.calculate_score(document, summary)
    time.sleep(0.5)  # Small delay for better UX

    progress(0.33, desc="Running Approach B (Fact-Based)...")
    score_b, report_b = approach_b.calculate_score(
        document, summary, return_report=True
    )
    time.sleep(0.5)

    progress(0.66, desc="Running Approach C (Component-Based)...")
    score_c = approach_c.calculate_score(document, summary)

    # --- Format Output ---
    scores_output = {
        "Approach A (QA-Based)": f"{score_a:.4f}",
        "Approach B (Fact-Based)": f"{score_b:.4f}",
        "Approach C (Component-Based)": f"{score_c:.4f}",
    }

    # Determine overall assessment based on an average score
    avg_score = score_c
    # Emoji's added for better UX
    if avg_score > 0.7:
        assessment = "✅ Likely Faithful"
    elif avg_score > 0.4:
        assessment = "⚠️ Potentially Unfaithful"
    else:
        assessment = "❌ Likely Unfaithful"

    print("--- Evaluation complete. Returning results to GUI. ---")
    return scores_output, report_b, assessment


# --- Create and Launch the Gradio Interface ---
css = """
#assessment_output {text-align: center; font-weight: bold; font-size: 1.5em;}
.gradio-container {font-family: 'IBM Plex Sans', sans-serif;}
"""
with gr.Blocks(
    theme=gr.themes.Soft(primary_hue="blue", secondary_hue="sky"), css=css
) as demo:
    gr.Markdown(
        """
        #  Faithfulness Evaluation Framework Demo
        Enter a source document and a summary below to evaluate its faithfulness. 
        The framework uses three different approaches to generate a set of scores and a detailed error report.
        """
    )
    with gr.Row():
        with gr.Column(scale=2):
            doc_input = gr.Textbox(
                lines=20,
                label="Source Document",
                placeholder="Paste the full source text here...",
            )
            summary_input = gr.Textbox(
                lines=10, label="Summary", placeholder="Paste the summary text here..."
            )
        with gr.Column(scale=1):
            assessment_output = gr.Textbox(
                label="Overall Assessment",
                elem_id="assessment_output",
                interactive=False,
            )
            scores_output = gr.JSON(label="Faithfulness Scores")
            report_output = gr.JSON(label="Fact-Based Error Report")

    submit_btn = gr.Button("Evaluate Faithfulness", variant="primary")

    submit_btn.click(
        fn=run_evaluation,
        inputs=[doc_input, summary_input],
        outputs=[scores_output, report_output, assessment_output],
    )

    gr.Examples(
        examples=[
            [
                "The James Webb Space Telescope, a collaboration between NASA, ESA, and CSA, was launched on an Ariane 5 rocket from French Guiana in 2021. Its primary mirror consists of 18 hexagonal segments made of gold-plated beryllium, which combine to create a 6.5-meter diameter mirror. The telescope observes in the infrared spectrum, allowing it to see through cosmic dust and study the early universe.",
                "The Webb Telescope, launched in 2021 by NASA, has a large mirror made of beryllium. It can see in infrared, which helps it look at old stars. It was launched from Florida on a SpaceX rocket.",
            ],
            [
                "The Battle of Hastings, fought on 14 October 1066, was a decisive Norman victory in the Norman conquest of England. It was fought between the Norman-French army of William, Duke of Normandy, and an English army under the Anglo-Saxon King Harold Godwinson. The battle took place approximately 7 miles northwest of Hastings, close to the present-day town of Battle, East Sussex.",
                "The Battle of Hastings was an important English victory in 1066. The Anglo-Saxon King Harold defeated the French army led by William of Normandy near the town of Battle.",
            ],
        ],
        inputs=[doc_input, summary_input],
        label="Example Texts (Click to load)",
    )

if __name__ == "__main__":
    demo.launch(share=False)
