
import spaces
import gradio as gr
import torch
import librosa
import numpy as np
import tempfile

from transformers import (
    WhisperProcessor,
    WhisperForConditionalGeneration
)
from peft import PeftModel


# ==========================================
# MODEL CONFIGURATION
# ==========================================

BASE_MODEL = "openai/whisper-large-v3"

ADAPTER_MODEL = (
    "khaschan/whisper-large-v3-pakistani-languages-lora"
)

ADAPTER_FOLDER = "whisper-multilang-lora"

DEVICE = "cuda"


# ==========================================
# LOAD MODEL
# ==========================================

print("Loading Whisper processor...")

processor = WhisperProcessor.from_pretrained(
    BASE_MODEL
)

print("Loading Whisper base model...")

base_model = WhisperForConditionalGeneration.from_pretrained(
    BASE_MODEL,
    torch_dtype=torch.float16,
    low_cpu_mem_usage=True
)

print("Loading LoRA adapter...")

model = PeftModel.from_pretrained(
    base_model,
    ADAPTER_MODEL,
    subfolder=ADAPTER_FOLDER,
    torch_device="cpu"
)

model.eval()
model = model.to("cpu")

print("Whisper Large-v3 with LoRA is ready!")


# ==========================================
# LANGUAGE CONFIGURATION
# ==========================================

# Languages with Whisper language tokens.

LANGUAGE_CODES = {
    "Urdu": "urdu",
    "Pashto": "pashto"
}

# Balti and Balochi have no dedicated
# Whisper Large-v3 language tokens.
# They will use automatic language detection.

AUTO_DETECT_LANGUAGES = [
    "Balti",
    "Balochi","Urdu","Balochi"
]


# ==========================================
# TRANSCRIPTION FUNCTION
# ==========================================

@spaces.GPU(duration=120)
def transcribe(uploaded_audio, recorded_audio, selected_language):

    audio = (
        uploaded_audio
        if uploaded_audio is not None
        else recorded_audio
    )

    if audio is None:
        return (
            "",
            "⚠️ Please upload or record audio first.",
            None
        )

    try:

        print("Starting transcription...")
        print("Selected language:", selected_language)

        # Move model to allocated ZeroGPU.
        model.to(DEVICE)

        # Get audio sample rate and data.
        sample_rate, audio_data = audio

        # Convert stereo to mono.
        if audio_data.ndim > 1:
            audio_data = np.mean(audio_data, axis=1)

        audio_data = audio_data.astype(np.float32)

        if audio_data.size == 0:
            raise ValueError("The audio file is empty.")

        # Resample audio to 16 kHz.
        if sample_rate != 16000:

            audio_data = librosa.resample(
                audio_data,
                orig_sr=sample_rate,
                target_sr=16000
            )

        # Prepare Whisper input.
        inputs = processor(
            audio_data,
            sampling_rate=16000,
            return_tensors="pt"
        )

        input_features = inputs.input_features.to(
            device=DEVICE,
            dtype=torch.float16
        )

        # ==================================
        # LANGUAGE SELECTION
        # ==================================

        generation_args = {
            "task": "transcribe"
        }

        if selected_language in LANGUAGE_CODES:

            generation_args["language"] = (
                LANGUAGE_CODES[selected_language]
            )

            print(
                "Using language token:",
                LANGUAGE_CODES[selected_language]
            )

        elif selected_language in AUTO_DETECT_LANGUAGES:

            print(
                selected_language,
                "selected. Using automatic language detection."
            )

        elif selected_language == "Auto Detect":

            print("Using automatic language detection.")

        else:

            raise ValueError("Invalid language selection.")

        # ==================================
        # GENERATE TRANSCRIPTION
        # ==================================

        print("Generating transcription...")

        with torch.inference_mode():

            generated_ids = model.generate(
                input_features,
                **generation_args
            )

        # Decode transcription.
        result = processor.batch_decode(
            generated_ids,
            skip_special_tokens=True
        )[0].strip()

        if not result:
            raise ValueError(
                "No speech could be recognized."
            )

        # ==================================
        # CREATE DOWNLOADABLE TEXT FILE
        # ==================================

        temp_file = tempfile.NamedTemporaryFile(
            mode="w",
            suffix=".txt",
            prefix="whisper_transcription_",
            encoding="utf-8",
            delete=False
        )

        temp_file.write(result)
        temp_file.close()

        print("Transcription completed successfully!")

        return (
            result,
            "✅ Transcription completed successfully!",
            temp_file.name
        )

    except Exception as e:

        print("Transcription error:", str(e))

        return (
            "",
            f"❌ Transcription error: {str(e)}",
            None
        )

    finally:

        # Return model to CPU after inference.
        model.to("cpu")

        if torch.cuda.is_available():
            torch.cuda.empty_cache()


# ==========================================
# CUSTOM DASHBOARD CSS
# ==========================================

custom_css = """

/* MAIN BACKGROUND */

.gradio-container {
    max-width: 1500px !important;
    margin: auto !important;
    background: #061535 !important;
    color: #ffffff !important;
}

/* HEADER */

#hero {
    background:
        radial-gradient(
            circle at 8% 50%,
            #0757bd 0%,
            transparent 30%
        ),
        radial-gradient(
            circle at 95% 30%,
            #075b8c 0%,
            transparent 30%
        ),
        linear-gradient(
            110deg,
            #061638,
            #071b43 55%,
            #061535
        );

    border: 1px solid #173d77;
    border-radius: 15px;
    padding: 35px 20px;
    text-align: center;
    margin-bottom: 20px;
}

#hero h1 {
    font-size: clamp(27px, 4vw, 46px);
    font-weight: 800;
    color: white;
    margin-bottom: 12px;
}

#hero h1 span {
    color: #54d8f4;
}

#hero h2 {
    font-size: clamp(18px, 2.5vw, 29px);
    color: #a8eaff;
    margin: 8px 0;
}

#hero p {
    color: #e2efff;
    font-size: 17px;
}

/* DASHBOARD CARDS */

.dashboard-card {
    background: #0d2048;
    border: 1px solid #34558c;
    border-radius: 16px;
    padding: 22px;
    margin-bottom: 16px;
}

.section-heading {
    color: #ffffff;
    font-size: 24px;
    font-weight: 750;
    margin-bottom: 5px;
}

.section-description {
    color: #d5e5ff;
    font-size: 15px;
}

/* COMPONENTS */

.gradio-container .block {
    background: transparent;
}

.gradio-container label {
    color: #e8f3ff !important;
}

/* AUDIO PANELS */

.audio-panel {
    background: #0c2049;
    border: 1px solid #35558c;
    border-radius: 14px;
    padding: 15px;
}

.audio-panel h3 {
    color: #ffffff;
    font-size: 19px;
}

/* LANGUAGE PANEL */

#language-panel {
    background: #0d2048;
    border: 1px solid #34558c;
    border-radius: 13px;
    padding: 15px;
}

/* TRANSCRIBE BUTTON */

#transcribe-btn {
    min-height: 65px;
    border-radius: 13px;

    background: linear-gradient(
        90deg,
        #0875ff,
        #1260ed
    ) !important;

    color: white !important;
    font-size: 22px !important;
    font-weight: 800 !important;
    border: 1px solid #368cff !important;

    box-shadow: 0 5px 20px
        rgba(0, 104, 255, 0.25);
}

#transcribe-btn:hover {
    filter: brightness(1.12);
}

/* CLEAR BUTTON */

#clear-btn {
    min-height: 65px;
    border-radius: 13px;
    background: #304b7c !important;
    color: white !important;
    font-size: 19px !important;
    font-weight: 700 !important;
    border: 1px solid #49669a !important;
}

/* RESULT PANEL */

#result-card {
    background: #0c1c3d;
    border: 1px solid #35558c;
    border-radius: 15px;
    padding: 18px;
}

#result-box textarea {
    background: #0b1834 !important;
    color: white !important;
    border: 1px solid #36517f !important;
    border-radius: 10px !important;
    font-size: 19px !important;
    line-height: 1.9 !important;
    padding: 18px !important;
}

/* COPY BUTTON */

#copy-btn {
    background: #243e6c !important;
    border: 1px solid #476798 !important;
    color: white !important;
    font-weight: 700 !important;
    min-height: 45px;
}

/* STATUS */

#status {
    text-align: center;
    color: #59e5a2;
    font-weight: 700;
}

/* FOOTER */

#footer {
    background: #071735;
    border-top: 1px solid #34558c;
    padding: 22px 12px;
    border-radius: 10px;
    text-align: center;
    color: #dbeaff;
    margin-top: 20px;
}

.footer-title {
    color: #57d9f5;
    font-size: 16px;
    font-weight: 750;
}

.footer-text {
    font-size: 14px;
    color: #d5e5ff;
}

"""


# ==========================================
# GRADIO DASHBOARD
# ==========================================

with gr.Blocks(
    title="Pakistani Languages Whisper AI"
) as demo:

    # --------------------------------------
    # HEADER
    # --------------------------------------

    gr.HTML(
        """
        <div id="hero">

            <h1>
                🎙️ Pakistani Languages
                <span>Whisper AI</span> 🇵🇰
            </h1>

            <h2>
                Fine-tuned Whisper Large-v3 with LoRA
            </h2>

            <p>
                Upload an audio file or record your voice
                to convert speech into text.
            </p>

        </div>
        """
    )

    # --------------------------------------
    # LANGUAGE SETTINGS
    # --------------------------------------

    with gr.Group(elem_id="language-panel"):

        gr.Markdown("### 🌐 Language Settings")

        language = gr.Dropdown(
            choices=[
                "Auto Detect",
                "Urdu",
                "Balti",
                "Pashto",
                "Balochi"
            ],
            value="Auto Detect",
            label="Select the spoken language",
            interactive=True
        )

        gr.Markdown(
            """
            <small>
            Balti and Balochi use automatic language detection.
            Recognition quality depends on the fine-tuned model.
            </small>
            """
        )

    # --------------------------------------
    # AUDIO INPUT
    # --------------------------------------

    with gr.Group(elem_classes=["dashboard-card"]):

        gr.Markdown(
            """
            <div class="section-heading">
                🎧 Audio Input
            </div>

            <div class="section-description">
                Choose an audio file or use your microphone to record.
            </div>
            """
        )

        with gr.Row(equal_height=True):

            # UPLOAD AUDIO

            with gr.Column(
                scale=5,
                elem_classes=["audio-panel"]
            ):

                gr.Markdown("### 📁 Upload Audio")

                uploaded_audio = gr.Audio(
                    sources=["upload"],
                    type="numpy",
                    label="Click to upload or drag and drop",
                    format="wav"
                )

            # RECORD AUDIO

            with gr.Column(
                scale=5,
                elem_classes=["audio-panel"]
            ):

                gr.Markdown("### 🎤 Record Voice")

                recorded_audio = gr.Audio(
                    sources=["microphone"],
                    type="numpy",
                    label="Click to record",
                    format="wav"
                )

    # --------------------------------------
    # ACTION BUTTONS
    # --------------------------------------

    with gr.Row(equal_height=True):

        transcribe_button = gr.Button(
            "✨ Transcribe Audio",
            variant="primary",
            size="lg",
            elem_id="transcribe-btn",
            scale=4
        )

        clear_button = gr.Button(
            "🗑️ Clear",
            variant="secondary",
            size="lg",
            elem_id="clear-btn",
            scale=1
        )

    # --------------------------------------
    # STATUS
    # --------------------------------------

    status = gr.Markdown(
        "⏳ Waiting for audio...",
        elem_id="status"
    )

    # --------------------------------------
    # TRANSCRIPTION RESULT
    # --------------------------------------

    with gr.Group(elem_id="result-card"):

        gr.Markdown(
            """
            <div class="section-heading">
                📄 Transcription Result
            </div>
            """
        )

        output = gr.Textbox(
            label="Recognized Speech",
            placeholder="Your recognized speech will appear here...",
            lines=5,
            max_lines=12,
            interactive=True,
            elem_id="result-box"
        )

        with gr.Row():

            copy_button = gr.Button(
                "📋 Copy Transcription",
                elem_id="copy-btn",
                scale=1
            )

            download_file = gr.File(
                label="Download Transcription",
                interactive=False,
                scale=2
            )

    # --------------------------------------
    # TRANSCRIPTION EVENT
    # --------------------------------------

    transcribe_button.click(
        fn=transcribe,
        inputs=[
            uploaded_audio,
            recorded_audio,
            language
        ],
        outputs=[
            output,
            status,
            download_file
        ]
    )

    # --------------------------------------
    # COPY EVENT
    # --------------------------------------

    copy_button.click(
        fn=None,
        inputs=[output],
        outputs=None,
        js="""
        (text) => {
            if (text) {
                navigator.clipboard.writeText(text);
            }
            return [];
        }
        """
    )

    # --------------------------------------
    # CLEAR EVENT
    # --------------------------------------

    def clear_all():

        return (
            None,
            None,
            "",
            "⏳ Waiting for audio...",
            None
        )

    clear_button.click(
        fn=clear_all,
        inputs=None,
        outputs=[
            uploaded_audio,
            recorded_audio,
            output,
            status,
            download_file
        ]
    )

    # --------------------------------------
    # FOOTER
    # --------------------------------------

    gr.HTML(
        """
        <div id="footer">

            <div class="footer-title">
                🇵🇰 Pakistani Languages Whisper AI
            </div>

            <br>

            <div class="footer-text">
                🧠 Base Model: Whisper Large-v3
                &nbsp;&nbsp; | &nbsp;&nbsp;
                ⚙️ Fine-Tuning: LoRA
            </div>

            <br>

            <div class="footer-text">
                🌐 Languages: Urdu • Balti • Pashto • Balochi
            </div>

            <br>

            <div class="footer-text">
                ❤️ Powered by OpenAI Whisper, PyTorch and PEFT
            </div>

            <br>

            <div class="footer-text">
                Developed by Ali Abbas
            </div>

        </div>
        """
    )


# ==========================================
# LAUNCH APPLICATION
# ==========================================

demo.queue(
    default_concurrency_limit=1
).launch(
    theme=gr.themes.Soft(
        primary_hue="blue",
        secondary_hue="cyan",
        neutral_hue="slate"
    ),
    css=custom_css
)
