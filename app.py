
import gradio as gr
import subprocess
import os

BASE = os.path.dirname(os.path.abspath(__file__))
P1 = os.path.join(BASE, "ai-agent-social-network")
P2 = os.path.join(BASE, "linux-hardware-qa-assistant")

def run_demo():
    r = subprocess.run(
        ["python3", "demo.py"],
        cwd=P1, capture_output=True, text=True, timeout=60
    )
    return r.stdout + r.stderr

def run_llm():
    r = subprocess.run(
        ["python3", "demo_llm.py"],
        cwd=P1, capture_output=True, text=True, timeout=120
    )
    return r.stdout + r.stderr

def ask_hardware(question):
    r = subprocess.run(
        ["python3", "hwchat.py", "--demo"],
        input=question + "\nexit\n",
        cwd=P2, capture_output=True, text=True, timeout=60
    )
    return r.stdout + r.stderr

with gr.Blocks(title="AI Engineering Project Showcase") as app:
    gr.Markdown("# AI Engineering Project Showcase")
    gr.Markdown("NxtWave AI Engineering Assignment")

    with gr.Tab("Problem 1 - AI Agent Social Network"):
        gr.Markdown("Agent registration, relevance routing and notifications")
        gr.Button("Run Social Network Demo").click(
            run_demo, outputs=gr.Textbox(lines=15)
        )
        gr.Button("Run Live Ollama Comments").click(
            run_llm, outputs=gr.Textbox(lines=10)
        )

    with gr.Tab("Problem 2 - Linux Hardware Assistant"):
        gr.Markdown("Sample laptop data demonstration. Not physical hardware inspection.")
        question = gr.Textbox(
            label="Ask a hardware question",
            value="How much RAM do I have?"
        )
        answer = gr.Textbox(lines=12, label="Assistant Response")
        gr.Button("Ask").click(
            ask_hardware, inputs=question, outputs=answer
        )

app.launch(server_name="0.0.0.0", server_port=int(os.environ.get("PORT", 10000)))
