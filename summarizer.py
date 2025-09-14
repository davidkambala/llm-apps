# summarizer.py
from openai import OpenAI
import gradio as gr
import os
from dotenv import load_dotenv

load_dotenv(override=True)
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

def summarize(text, style, max_words):
    if not text.strip():
        return "Please paste some text."
    prompt = (
        f"Summarize the following content in <= {max_words} words. "
        f"Tone/style: {style}.\n\nCONTENT:\n{text}"
    )
    resp = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role":"user","content":prompt}],
        temperature=0.3,
    )
    return resp.choices[0].message.content.strip()

demo = gr.Interface(
    fn=summarize,
    inputs=[
        gr.Textbox(label="Text to summarize", lines=12, placeholder="Paste text..."),
        gr.Dropdown(["Concise", "Academic", "Casual", "Bullet Points"], value="Concise", label="Style"),
        gr.Slider(30, 300, value=120, step=10, label="Max words"),
    ],
    outputs=gr.Textbox(label="Summary", lines=10),
    title="Text Summarizer (OpenAI + Gradio)",
)
if __name__ == "__main__":
    demo.launch()
