# speech_to_notes.py
from openai import OpenAI
import gradio as gr
import os, io, base64
from dotenv import load_dotenv

load_dotenv(override=True)

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

def transcribe_and_note(audio):
    if audio is None:
        return "Please record or upload audio.", ""
    # gradio passes (sample_rate, data) OR a filepath depending on version; handle both
    if isinstance(audio, str):  # path
        audio_file = open(audio, "rb")
    else:
        sr, data = audio
        import soundfile as sf
        buf = io.BytesIO()
        sf.write(buf, data, sr, format="WAV")
        buf.seek(0)
        audio_file = buf

    # 1) Transcribe
    transcript = client.audio.transcriptions.create(
        model="gpt-4o-mini-transcribe",  # use whisper-1 if preferred
        file=audio_file,
        response_format="text",
        # language="en"  # optionally force language
    )

    text = transcript if isinstance(transcript, str) else str(transcript)
    # 2) Convert to meeting-style notes
    prompt = (
        "Turn this transcript into clean, concise bullet notes with headings, "
        "action items (with owners if mentioned), and key decisions.\n\n"
        f"TRANSCRIPT:\n{text}"
    )
    notes = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role":"user","content":prompt}],
        temperature=0.2,
    ).choices[0].message.content

    return text.strip(), notes.strip()

demo = gr.Interface(
    fn=transcribe_and_note,
    inputs=gr.Audio(sources=["microphone","upload"], type="filepath", label="Speak or upload audio"),
    outputs=[gr.Textbox(label="Raw Transcript", lines=10), gr.Markdown(label="Notes")],
    title="Speech to Notes (OpenAI + Gradio)",
    description="Transcribe audio, then auto-format as concise meeting notes."
)
if __name__ == "__main__":
    demo.launch()
