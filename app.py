
import spaces
import gradio as gr
import torch
import librosa
import numpy as np

from transformers import (
    WhisperProcessor,
    WhisperForConditionalGeneration
)
from peft import PeftModel


# =====================================
# MODEL CONFIGURATION
# =====================================

BASE_MODEL = "openai/whisper-large-v3"
ADAPTER_MODEL = "khaschan/whisper-large-v3-pakistani-languages-lora"
ADAPTER_FOLDER = "whisper-multilang-lora"


# =====================================
# LOAD MODEL
# =====================================

print("Loading Whisper processor...")

processor = WhisperProcessor.from_pretrained(BASE_MODEL)

print("Loading Whisper base model...")

base_model = WhisperForConditionalGeneration.from_pretrained(
    BASE_MODEL,
    torch_dtype=torch.float16
)

print("Loading LoRA adapter...")

model = PeftModel.from_pretrained(
    base_model,
    ADAPTER_MODEL,
    subfolder=ADAPTER_FOLDER,
    torch_device="cpu"
)

model.eval()
model = model.to("cuda")

print("Fine-tuned Whisper model is ready!")


# =====================================
# TRANSCRIPTION FUNCTION
# =====================================

@spaces.GPU(duration=120)
def transcribe(audio):

    if audio is None:
        return "Please record or upload audio first."

    try:

        # Gradio returns sample rate first
        sample_rate, audio_data = audio

        # Convert stereo to mono
        if audio_data.ndim > 1:
            audio_data = np.mean(audio_data, axis=1)

        audio_data = audio_data.astype(np.float32)

        # Resample audio
        if sample_rate != 16000:
            audio_data = librosa.resample(
                audio_data,
                orig_sr=sample_rate,
                target_sr=16000
            )

        # Prepare model input
        inputs = processor(
            audio_data,
            sampling_rate=16000,
            return_tensors="pt"
        )

        input_features = inputs.input_features.to(
            device="cuda",
            dtype=next(model.parameters()).dtype
        )

        # Generate transcription
        with torch.no_grad():
            generated_ids = model.generate(
                input_features,
                task="transcribe"
            )

        result = processor.batch_decode(
            generated_ids,
            skip_special_tokens=True
        )[0]

        return result.strip()

    except Exception as e:
        print("Transcription error:", str(e))
        return f"Transcription error: {str(e)}"


# =====================================
# CUSTOM DESIGN
# =====================================

custom_css = """
.gradio-container {
    max-width: 1050px !important;
    margin: auto !important;
}

#main-title {
    text-align: center;
    padding: 25px 10px 10px 10px;
}

#main-title h1 {
    font-size: 34px;
    font-weight: 750;
}

#main-title p {
    font-size: 16px;
    opacity: 0.8;
}

.section-heading {
    font-size: 19px;
    font-weight: 650;
    margin-bottom: 12px;
}

#transcribe-btn {
    min-height: 52px;
    font-size: 17px;
    font-weight: 650;
}

#result-box textarea {
    font-size: 16px !important;
    line-height: 1.7 !important;
}

.footer {
    text-align: center;
    opacity: 0.65;
    padding: 20px;
    font-size: 13px;
}
"""


# =====================================
# GRADIO INTERFACE
# =====================================

with gr.Blocks(
    theme=gr.themes.Soft(),
    css=custom_css,
    title="Pakistani Languages Whisper AI"
) as demo:

    # Header
    gr.Markdown(
        """
        # 🎙️ Pakistani Languages Whisper AI

        **AI-powered speech recognition using my fine-tuned
        Whisper Large-v3 LoRA model.**

        Upload an audio file or record your voice to generate
        a transcription.
        """,
        elem_id="main-title"
    )

    gr.Markdown("---")

    # Audio section
    with gr.Group():

        gr.Markdown("### 🎧 Audio Input")

        gr.Markdown(
            "Choose an audio file or use your microphone to record."
        )

        audio = gr.Audio(
            sources=["upload", "microphone"],
            type="numpy",
            label="Audio Recording",
            format="wav"
        )

    # Buttons
    with gr.Row():

        transcribe_button = gr.Button(
            "✨ Transcribe Audio",
            variant="primary",
            size="lg",
            elem_id="transcribe-btn",
            scale=4
        )

        clear_button = gr.Button(
            "Clear",
            variant="secondary",
            size="lg",
            scale=1
        )

    gr.Markdown("---")

    # Result section
    gr.Markdown("### 📝 Transcription Result")

    output = gr.Textbox(
        label="Recognized Speech",
        placeholder="Your transcribed text will appear here...",
        lines=7,
        max_lines=15,
        interactive=False,
        elem_id="result-box"
    )

    # Button actions
    transcribe_button.click(
        fn=transcribe,
        inputs=audio,
        outputs=output
    )

    clear_button.click(
        fn=lambda: (None, ""),
        inputs=None,
        outputs=[audio, output]
    )

    gr.Markdown(
        """
        ---

        <div class="footer">
        Powered by OpenAI Whisper Large-v3 + LoRA Fine-tuning<br>
        Pakistani Languages Speech Recognition Demo
        </div>
        """
    )


# =====================================
# LAUNCH
# =====================================

demo.queue().launch()
