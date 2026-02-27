# Local RAG Chatbot

A local Retrieval-Augmented Generation (RAG) application that allows users to upload documents and ask questions based strictly on their content.  
The system runs fully offline using local models, with no external APIs, no API keys, and no usage limits.

---

**Features**
- Document-based question answering  
- PDF and DOCX document ingestion  
- Semantic search using embeddings  
- Vector database for fast retrieval  
- Local LLM inference with Ollama  
- Fully offline execution  
- Guardrails to prevent hallucination  

---

**Requirements**
- Python 3.13+  
- Ollama  

---

**Setup**
1. Create a virtual environment  
   `python -m venv venv`

2. Activate the environment  

   Windows  
   `venv\Scripts\activate`

   Linux / macOS  
   `source venv/bin/activate`

3. Install dependencies  
   `pip install -r requirements.txt`

4. Start Ollama  
   `ollama serve`

5. Run the application  
   `python main.py`

---

**Usage**
- Upload a PDF or DOCX document  
- Ask questions related to the uploaded content  
- The system answers only if the information exists in the document  
