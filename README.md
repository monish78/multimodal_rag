# Multimodal RAG (FAISS / NumPy)

This project stores embeddings locally and retrieves nearest neighbors using:

- **FAISS** when available (fast)
- **NumPy fallback** when FAISS can’t be installed for your Python/OS (still works)

This avoids the **ChromaDB + Python 3.14** compatibility issue entirely.

## Setup (PowerShell)

```powershell
cd C:\Moni\Multimodal_RAG

.\.env\Scripts\Activate.ps1
python -m pip install -U pip
pip install -r .\requirements.txt
```

Run the demo:

```powershell
python .\test_multimodal_rag.py
```

## Notes on FAISS

On Windows, `faiss-cpu` may not have wheels for very new Python versions. If `pip install faiss-cpu` fails, you can:

- keep using the **NumPy fallback** (no extra steps), or
- use a Python version that has FAISS wheels available, or
- install via Conda (often the easiest on Windows).

