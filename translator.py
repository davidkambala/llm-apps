# translator.py
from openai import OpenAI
import gradio as gr
import os
from dotenv import load_dotenv

load_dotenv(override=True)

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

def translate(text, target_lang):
    if not text.strip():
        return "Type something to translate."
    prompt = (
        f"Translate the following text into {target_lang}. "
        "Preserve meaning and tone; be natural.\n\n"
        f"TEXT:\n{text}"
    )
    resp = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role":"user","content":prompt}],
        temperature=0.2,
    )
    return resp.choices[0].message.content.strip()

demo = gr.Interface(
    fn=translate,
    inputs=[gr.Textbox(label="Text", lines=7),
            gr.Dropdown(["English","French","Arabic","Swahili","Turkish"], value="French", label="Target language")],
    outputs=gr.Textbox(label="Translation", lines=7),
    title="Translator (OpenAI + Gradio)",
)
if __name__ == "__main__":
    demo.launch()
