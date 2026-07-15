# 💰 FinAdvisor AI — Ollama RAG Demo

A Retrieval-Augmented Generation (RAG) chatbot built with **Streamlit** and **Ollama**, styled as a modern finance-management assistant. Ask questions about budgeting, savings, and financial literacy, and get answers grounded in a local knowledge base — no cloud APIs, no data leaving your machine.

![App Screenshot](assets/screenshot.png)

> 📸 Screenshot location: `assets/screenshot.png` — place your app screenshot at this path in the repo (create an `assets/` folder at the project root if it doesn't exist yet).

---

## ✨ Features

- 🔎 **Retrieval-Augmented Generation** — embeds a local text dataset and retrieves the most relevant chunks via cosine similarity before generating a response.
- 💬 **Modern chat UI** — built with Streamlit's native chat elements (`st.chat_message`, `st.chat_input`) for a familiar conversational experience.
- 📊 **Live dashboard** — metric cards showing knowledge base size, questions asked, and system status.
- 🏦 **Finance-themed design** — custom CSS with an emerald/gold color palette suited for money-management use cases.
- ⚙️ **Configurable retrieval** — adjust the number of retrieved chunks and toggle similarity scores from the sidebar.
- 🔒 **Fully local** — powered by [Ollama](https://ollama.com/), so both embedding and language models run on your own hardware.

---

## 🛠️ Tech Stack

| Component         | Technology                                               |
| ----------------- | -------------------------------------------------------- |
| UI Framework      | [Streamlit](https://streamlit.io/)                       |
| LLM Runtime       | [Ollama](https://ollama.com/)                            |
| Embedding Model   | `hf.co/CompendiumLabs/bge-base-en-v1.5-gguf:Q4_K_M`      |
| Language Model    | `hf.co/bartowski/Llama-3.2-1B-Instruct-GGUF:latest`      |
| Similarity Metric | Cosine similarity (pure Python, no vector DB dependency) |

---

## 📁 Project Structure

```
.
├── app.py                # Main Streamlit application
├── finance-point.txt     # Knowledge base (auto-generated on first run if missing)
├── assets/
│   └── screenshot.png    # App screenshot used in this README
└── README.md
```

---

## 🚀 Getting Started

### Prerequisites

- Python 3.9+
- [Ollama](https://ollama.com/download) installed and running locally

### 1. Clone the repository

```bash
git clone https://github.com/ramgopal-reddy/Finance_AI_Ollama_App.git
cd Finance_AI_Ollama_App
```

### 2. Install dependencies

```bash
pip install streamlit ollama
```

### 3. Pull the required Ollama models

```bash
ollama pull hf.co/CompendiumLabs/bge-base-en-v1.5-gguf:Q4_K_M
ollama pull hf.co/bartowski/Llama-3.2-1B-Instruct-GGUF:latest
```

### 4. Run the app

```bash
streamlit run app.py
```

The app will open at `http://localhost:8501`. On first launch, it will:

1. Create a default `finance-point.txt` knowledge base if one doesn't exist.
2. Generate embeddings for each line/chunk (progress shown in the UI).
3. Be ready to answer your questions in the chat interface.

---

## 💡 Usage

- Type a question in the chat box, or click one of the suggested prompts (e.g. _"What is personal finance?"_).
- The sidebar shows the **retrieved context chunks** and similarity scores used to ground each answer.
- Adjust **Chunks to retrieve** in the sidebar to control how much context is passed to the model.
- Use **Clear conversation** to reset the chat history.

---

## 📝 Customizing the Knowledge Base

Replace or edit `finance-point.txt` with your own content — one fact/chunk per line. Delete the file (or clear Streamlit's cache) and rerun the app to regenerate embeddings from your new dataset.

---

## 📄 License

This project is open source and available under the [MIT License](LICENSE).
