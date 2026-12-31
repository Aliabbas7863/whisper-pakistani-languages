# 🇵🇰 Pakistani Languages Whisper AI

<div align="center">

![Pakistani Languages Whisper AI Dashboard](assets/demo.png)

**Speech Recognition for Pakistani Languages using Fine-Tuned Whisper Large-v3 and LoRA**

[Hugging Face Demo](https://huggingface.co/spaces/khaschan/whisper-pakistani-languages-demo-Agent) • [Fine-Tuned Model](https://huggingface.co/khaschan/whisper-large-v3-pakistani-languages-lora)

</div>

---

## 📌 Project Overview

Pakistani Languages Whisper AI is a speech recognition project based on **OpenAI Whisper Large-v3**, fine-tuned using **Low-Rank Adaptation (LoRA)** for Pakistani languages.

The project aims to convert spoken audio into written text and provide an easy-to-use interface for speech transcription.

The model has been fine-tuned to support the following four languages:

- Urdu
- Balti
- Pashto
- Balochi

The project uses Hugging Face Transformers and PEFT to load and run the fine-tuned model.

##  DEMO IMAGE 
<img width="757" height="558" alt="Screenshot 2026-12-31 123522" src="https://github.com/user-attachments/assets/d4912fe2-5810-4623-86ae-15d6394dedf4" />


<img width="1012" height="598" alt="Screenshot 2026-12-31 123612" src="https://github.com/user-attachments/assets/55463cfd-d1e9-41e8-a8c5-b708c48bd8e9" />



## ✨ Features

- 🎙️ **Microphone Recording:** Record audio directly through your microphone.
- 📁 **Audio Upload:** Upload an audio file for transcription.
- 🗣️ **Multilingual Support:** Supports Urdu, Balti, Pashto, and Balochi.
- 🤖 **AI Speech Recognition:** Uses a fine-tuned Whisper Large-v3 model.
- ⚡ **LoRA Fine-Tuning:** Uses parameter-efficient fine-tuning.
- 📋 **Copy Transcription:** Easily copy the generated text.
- 📥 **Download Transcription:** Download the transcription result.
- 🌐 **Web Interface:** Simple and interactive Gradio dashboard.
- ☁️ **Hugging Face Deployment:** Hosted as an interactive Hugging Face Space.

## 🧠 Model Architecture

| Component | Details |
|---|---|
| Base Model | OpenAI Whisper Large-v3 |
| Fine-Tuning Method | LoRA |
| Framework | Hugging Face Transformers |
| PEFT Library | PEFT |
| Deep Learning Framework | PyTorch |
| Audio Processing | Librosa |
| Interface | Gradio |
| Deployment | Hugging Face Spaces |

### LoRA Configuration

- Rank (r): 32
- Alpha: 64
- Target Modules: `q_proj`, `v_proj`

## 🛠️ Technologies Used

- Python
- PyTorch
- Hugging Face Transformers
- PEFT
- LoRA
- Whisper Large-v3
- Gradio
- Librosa
- NumPy
- SoundFile

## 📂 Project Structure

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

## 🚀 Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/Aliabbas7863/whisper-pakistani-languages.git
```

### 2. Navigate to the Project Directory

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

### 4. Install Dependencies

```bash
pip install -r requirements.txt
```

### 5. Run the Application

```bash
python app.py
```

## 🎧 How to Use

1. Open the application.
2. Select a language or choose Auto Detect.
3. Upload an audio file or record audio using your microphone.
4. Click **Transcribe Audio**.
5. Wait for the AI model to process the audio.
6. View your transcription.
7. Copy or download the generated text.

## 🔗 Project Links

| Resource | Link |
|---|---|
| Hugging Face Demo | [Open Demo](https://huggingface.co/spaces/khaschan/whisper-pakistani-languages-demo-Agent) |
| Fine-Tuned Model | [View Model](https://huggingface.co/khaschan/whisper-large-v3-pakistani-languages-lora) |
| GitHub Repository | [View Repository](https://github.com/Aliabbas7863/whisper-pakistani-languages) |

## 🎯 Project Objective

The main objective of this project is to explore and improve automatic speech recognition for Pakistani languages through fine-tuning large speech recognition models.

By using LoRA, the project adapts a pretrained Whisper model to the target languages while reducing the number of trainable parameters compared with full-model fine-tuning.

## 👨‍💻 Author

**Ali Abbas**

AI / Machine Learning Enthusiast

- GitHub: [Aliabbas7863](https://github.com/Aliabbas7863)
- Hugging Face: [khaschan](https://huggingface.co/khaschan)

---

<div align="center">

**Built with ❤️ using Python, Whisper, and LoRA**

</div>
