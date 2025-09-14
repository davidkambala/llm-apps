# image_captioner.py
from openai import OpenAI
import gradio as gr
import base64, os, io
from PIL import Image
from dotenv import load_dotenv

load_dotenv(override=True)

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

def pil_to_data_url(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="JPEG", quality=90)
    b64 = base64.b64encode(buf.getvalue()).decode("utf-8")
    return f"data:image/jpeg;base64,{b64}"

def caption(img, detail):
    if img is None:
        return "Please upload an image."
    data_url = pil_to_data_url(img)
    messages = [{
        "role":"user",
        "content": [
            {"type":"text","text":f"Describe this image in a {detail} level of detail."},
            {"type":"image_url","image_url":{"url": data_url}}
        ]
    }]
    resp = client.chat.completions.create(
        model="gpt-4o-mini",  # vision-capable
        messages=messages,
        temperature=0.2,
    )
    return resp.choices[0].message.content.strip()

demo = gr.Interface(
    fn=caption,
    inputs=[gr.Image(type="pil", label="Upload image"),
            gr.Dropdown(["brief", "normal", "very detailed"], value="normal", label="Detail level")],
    outputs=gr.Textbox(label="Caption", lines=8),
    title="Image Captioner (OpenAI Vision + Gradio)",
)
if __name__ == "__main__":
    demo.launch()
