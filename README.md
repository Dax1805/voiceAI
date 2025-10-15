# 🎙️ VoiceAI — Local Real-Time Voice Assistant

A fully local AI voice assistant that listens, transcribes, thinks, and speaks back — powered by **Whisper (STT)**, **Ollama (LLM)**, and **Piper (TTS)**.  
Everything runs locally using **FastAPI** as the orchestrator.

---

## 🧠 System Architecture

```
[ Microphone / Audio File ]
           │
           ▼
      Whisper (STT)
     → Converts Speech to Text
           │
           ▼
      Llama / Qwen (via Ollama)
     → Generates a Natural Response
           │
           ▼
      Piper (TTS)
     → Synthesizes Voice Reply
           │
           ▼
        Output: .wav file
```

---

## ⚙️ Prerequisites

- **Windows 10/11 (x64)**  
- **Python 3.10+ (venv recommended)**  
- **CUDA 13.0 + cuDNN 9.14+**  
- **NVIDIA GPU (e.g., GTX 1650 or above)**  
- **[Ollama](https://ollama.ai) installed locally**  
- **Piper models** downloaded (e.g., `en_US-amy-low.onnx`)

---

## 🏗️ Project Setup

### 1. Clone & Enter Project
```bash
git clone https://github.com/yourname/voiceAI.git
cd voiceAI
```

### 2. Create a Virtual Environment
```bash
python -m venv .venv
.venv\Scripts\activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

---

## 🔧 Environment Variables

Create a `.env` file in your project root:

```bash
# LLM
LLAMA_MODEL=qwen2.5:3b-instruct
LLAMA_ENDPOINT=http://127.0.0.1:11435  # Ollama port

# TTS (Piper)
PIPER_MODEL_PATH=C:/Users/danny/OneDrive/Desktop/voiceAI/models/piper/en_US-amy-low.onnx
PIPER_CONFIG_PATH=C:/Users/danny/OneDrive/Desktop/voiceAI/models/piper/en_US-amy-low.onnx.json

# Output Directory
OUT_DIR=C:/Users/danny/OneDrive/Desktop/voiceAI/out
```

✅ **Note:** Ollama defaults to port `11434`, but if you see logs like  
`Listening on 127.0.0.1:11435`, update your `.env` to match that port.

---

## 🚀 Running the System

### Step 1: Start Ollama
```bash
$env:OLLAMA_HOST="http://127.0.0.1:11435"
ollama serve
```

### Step 2: Start FastAPI App
```bash
python -m uvicorn server.main:app --host 127.0.0.1 --port 8010 --log-level debug
```

You should see something like:
```
Listening on 127.0.0.1:11435 (Ollama)
Uvicorn running on http://127.0.0.1:8010 (FastAPI)
```

---

## 🧩 API Endpoints

### `POST /transcribe`
Transcribe an uploaded audio file to text using Whisper.

### `POST /conversation`
Full voice loop:
1. Audio → Whisper (STT)
2. Text → Ollama (LLM)
3. Response → Piper (TTS)
4. Returns both text and synthesized audio file.

**Example response:**
```json
{
  "user_text": "What should I have for dinner?",
  "reply_text": "How about some grilled chicken with veggies?",
  "audio_file": "C:\\Users\\danny\\OneDrive\\Desktop\\voiceAI\\out\\reply.wav",
  "audio_size_bytes": 259116
}
```

### `GET /llm_health`
Check connectivity with Ollama server and confirm active port.

---

## 🧪 Quick Test

Send an audio clip to test the full loop:

```bash
curl -X POST "http://127.0.0.1:8010/conversation" ^
  -F "file=@C:\\Users\\danny\\Desktop\\sample.wav"
```

---

## 🩻 Troubleshooting

### ❌ `httpx.ConnectError: All connection attempts failed`
- Ollama isn’t running or is on a **different port**.  
  → Check with:
  ```bash
  curl http://127.0.0.1:11434/api/tags
  curl http://127.0.0.1:11435/api/tags
  ```
  Update `.env` accordingly.

---

### ❌ `bind: Only one usage of each socket address is permitted`
Another Ollama process is running. Stop it:
```powershell
netstat -ano | findstr :11434
Get-Process -Id <PID> | Stop-Process -Force
```

---

### ❌ `Library cublas64_12.dll not found`
Make sure your CUDA and cuDNN directories are added in `lifespan()`:
```python
os.add_dll_directory(r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.0\bin")
os.add_dll_directory(r"C:\Program Files\NVIDIA\CUDNN\v9.14\bin")
```

---

### ❌ “Reply: Be concise. Reply to: …”
This happens when Ollama’s chat format misfires.  
Handled in code:
```python
if reply_text.lower().startswith(("be concise", "reply to")):
    reply_text = "I'm here! What would you like to talk about?"
```

---

## 📁 Directory Structure

```
voiceAI/
├── server/
│   ├── main.py
│   ├── llm/
│   │   └── llama_client.py
│   ├── stt/
│   │   └── whisper_stream.py
│   └── tts/
│       └── piper_tts.py
├── models/
│   └── piper/
│       ├── en_US-amy-low.onnx
│       └── en_US-amy-low.onnx.json
├── out/
│   └── reply-*.wav
├── .env
└── requirements.txt
```

---

## 🧩 Tech Stack

| Component | Role | Library / Tool |
|------------|------|----------------|
| **STT** | Speech-to-text | Faster-Whisper |
| **LLM** | Text generation | Ollama (Qwen2.5 or Llama3) |
| **TTS** | Text-to-speech | Piper (onnx runtime) |
| **API** | Backend | FastAPI + Uvicorn |
| **GPU Accel** | CUDA/cuDNN + CTranslate2 | NVIDIA Stack |

---

## 💡 Future Enhancements
- 🎧 Real-time microphone streaming  
- 💬 Context-aware dialogue history  
- 🧠 Emotion-adaptive voice responses  
- 🪶 Lightweight CPU fallback mode

---

## 🏁 Author
**Daniel Jebakumar Immanuel**  
M.S. in Artificial Intelligence @ Northeastern University  
Email: immanuel.d@northeastern.edu 

