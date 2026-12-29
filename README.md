# 🇵🇰 Pakistani Languages Speech Recognition AI

### Fine-Tuned Whisper Large-v3 with LoRA

\<p align="center">
&#x20; \<img src="assets/demo.png" alt="Pakistani Languages Whisper AI Demo" width="100%">
\</p>

\<p align="center">
&#x20; \<b>An AI-powered Speech-to-Text system using Whisper Large-v3 and LoRA fine-tuning.\</b>
\</p>

\<p align="center">
&#x20; \<a href="[https://huggingface.co/khaschan/whisper-large-v3-pakistani-languages-lora](https://huggingface.co/khaschan/whisper-large-v3-pakistani-languages-lora)">
&#x20;   \<img src="[https://img.shields.io/badge/🤗%20Hugging%20Face-LoRA%20Model-yellow](https://img.shields.io/badge/🤗%20Hugging%20Face-LoRA%20Model-yellow)" alt="Hugging Face Model">
&#x20; \</a>
&#x20; \<a href="[https://huggingface.co/spaces/khaschan/whisper-pakistani-languages-demo-Agent](https://huggingface.co/spaces/khaschan/whisper-pakistani-languages-demo-Agent)">
&#x20;   \<img src="[https://img.shields.io/badge/🚀%20Live%20Demo-Try%20Now-blue](https://img.shields.io/badge/🚀%20Live%20Demo-Try%20Now-blue)" alt="Live Demo">
&#x20; \</a>
&#x20; \<img src="[https://img.shields.io/badge/Python-3.10%2B-blue](https://img.shields.io/badge/Python-3.10%2B-blue)" alt="Python">
&#x20; \<img src="[https://img.shields.io/badge/Framework-PyTorch-red](https://img.shields.io/badge/Framework-PyTorch-red)" alt="PyTorch">
&#x20; \<img src="[https://img.shields.io/badge/Fine--Tuning-LoRA-green](https://img.shields.io/badge/Fine--Tuning-LoRA-green)" alt="LoRA">
&#x20; \<img src="[https://img.shields.io/badge/UI-Gradio-orange](https://img.shields.io/badge/UI-Gradio-orange)" alt="Gradio">
\</p>

---

## 📌 Overview

**Pakistani Languages Whisper AI** is a speech recognition project built using OpenAI's **Whisper Large-v3** model and Parameter-Efficient Fine-Tuning (PEFT) with **Low-Rank Adaptation (LoRA)**.

The project explores adapting a powerful multilingual speech recognition model to Pakistani-language speech data.

It provides an interactive Gradio interface where users can upload an audio recording or record their voice through a microphone and generate a text transcription.

The goal is to explore and improve automatic speech recognition (ASR) for Pakistani-language audio using modern deep learning techniques.

## ✨ Key Features

- 🎙️ **Voice Recording:** Record audio directly through your microphone.
- 📁 **Audio Upload:** Upload an existing audio file for transcription.
- 🤖 **Fine-Tuned AI Model:** Uses Whisper Large-v3 with a custom LoRA adapter.
- ⚡ **Parameter-Efficient Fine-Tuning:** Uses LoRA to adapt the pretrained model without full-model fine-tuning.
- 📝 **Speech-to-Text:** Converts supported speech audio into text.
- 🌐 **Interactive Web Interface:** Simple and user-friendly Gradio application.
- 🤗 **Hugging Face Integration:** Model and interactive demo hosted on Hugging Face.

## 🧠 Model Architecture

The project uses a pretrained Whisper model combined with a LoRA adapter.

| Component          | Configuration             |
| ------------------ | ------------------------- |
| Base Model         | OpenAI Whisper Large-v3   |
| Fine-Tuning Method | LoRA                      |
| Framework          | PyTorch                   |
| Adapter Library    | Hugging Face PEFT         |
| LoRA Rank (r)      | 32                        |
| LoRA Alpha         | 64                        |
| Target Modules     | `q_proj`, `v_proj`        |
| Speech Processing  | Hugging Face Transformers |
| Audio Processing   | Librosa                   |
| Web Interface      | Gradio                    |

### How It Works

1. The user uploads an audio file or records speech using a microphone.
2. The audio is processed and prepared for the Whisper model.
3. The pretrained Whisper Large-v3 model uses the fine-tuned LoRA adapter.
4. The model generates a transcription.
5. The transcribed text is displayed in the Gradio interface.

## 🏗️ Project Architecture

```text
User Audio
    │
    ▼
Gradio Interface
    │
    ▼
Audio Preprocessing
    │
    ▼
Whisper Large-v3
    │
    ▼
Custom LoRA Adapter
    │
    ▼
Speech Recognition
    │
    ▼
Text Transcription
```

## 🛠️ Technologies Used

| Technology                | Purpose                      |
| ------------------------- | ---------------------------- |
| Python                    | Main programming language    |
| PyTorch                   | Deep learning framework      |
| Hugging Face Transformers | Pretrained Whisper model     |
| PEFT                      | LoRA adapter integration     |
| Librosa                   | Audio preprocessing          |
| NumPy                     | Numerical operations         |
| Gradio                    | Interactive web application  |
| Hugging Face Hub          | Model hosting and deployment |

## 📂 Repository Structure

```text
whisper-pakistani-languages/
│
├── app.py
├── requirements.txt
├── README.md
│
└── assets/
    └── demo.png
```

## 🚀 Getting Started

### 1. Clone the Repository

```bash
git clone https://github.com/Aliabbas7863/whisper-pakistani-languages.git
```

### 2. Navigate to the Project

```bash
cd whisper-pakistani-languages
```

### 3. Create a Virtual Environment

```bash
python -m venv venv
```

Activate it on Windows:

```bash
venv\Scripts\activate
```

On Linux/macOS:

```bash
source venv/bin/activate
```

### 4. Install Dependencies

```bash
pip install -r requirements.txt
```

### 5. Run the Application

```bash
python app.py
```

Open the local Gradio URL displayed in your terminal.

> **Note:** The application requires downloading the Whisper Large-v3 base model and the LoRA adapter. A GPU is recommended for faster inference. CPU execution may be considerably slower and requires sufficient memory. Make sure your local `app.py` is configured for the hardware you are using.

## 🤗 Pretrained Model & Demo

| Resource                | Link                                                                                                      |
| ----------------------- | --------------------------------------------------------------------------------------------------------- |
| Base Model              | [OpenAI Whisper Large-v3](https://huggingface.co/openai/whisper-large-v3)                                 |
| Fine-Tuned LoRA Adapter | [View on Hugging Face](https://huggingface.co/khaschan/whisper-large-v3-pakistani-languages-lora)         |
| Interactive Demo        | [Try the Live Application](https://huggingface.co/spaces/khaschan/whisper-pakistani-languages-demo-Agent) |

## 🔬 Fine-Tuning Approach

This project uses **Low-Rank Adaptation (LoRA)**, a parameter-efficient fine-tuning technique.

Instead of updating all parameters of the pretrained Whisper model, LoRA introduces trainable low-rank matrices into selected model layers.

Benefits include:

- Reduced number of trainable parameters.
- More efficient model adaptation.
- Smaller adapter checkpoints.
- Easier sharing and deployment of fine-tuned models.

The resulting adapter is integrated with the original Whisper Large-v3 model for inference.

## 🎯 Project Goals

- Explore speech recognition for Pakistani-language audio.
- Adapt multilingual speech recognition models using LoRA.
- Build practical AI applications using open-source models.
- Make speech-to-text technology accessible through a simple web interface.
- Continue experimenting with model accuracy and inference efficiency.

## 🔮 Future Improvements

- Expand and improve the speech dataset.
- Evaluate transcription quality across supported languages.
- Add language selection options.
- Improve transcription accuracy and robustness.
- Optimize inference for CPU environments.
- Add transcription download and export functionality.
- Improve the web interface and user experience.

## 👨‍💻 Author

**Ali Abbas**

Information Engineering Technology Student | AI & Machine Learning Enthusiast

Interested in Artificial Intelligence, Machine Learning, Deep Learning, Data Science, and Large Language Models.

\<p>   \<a href="[https://github.com/Aliabbas7863](https://github.com/Aliabbas7863)">GitHub\</a> •   \<a href="[https://huggingface.co/khaschan](https://huggingface.co/khaschan)">Hugging Face\</a> \</p>

## ⭐ Support

If you find this project interesting, consider giving the repository a ⭐ on GitHub.

Your support and feedback are appreciated!

---

\<p align="center">   \<b>Built with Python, PyTorch, Whisper and LoRA 🇵🇰\</b> \</p>
