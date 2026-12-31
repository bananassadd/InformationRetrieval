FROM python:3.13-slim

# LightGBM needs the OpenMP runtime
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# CPU-only PyTorch: the default Linux wheel pulls in several GB of CUDA libraries
RUN pip install --no-cache-dir torch==2.16.0 --index-url https://download.pytorch.org/whl/cpu
COPY requirements-docker.txt .
RUN pip install --no-cache-dir -r requirements-docker.txt

# Download the embedding model and embed the corpus now, so the container starts without internet access
COPY engine.py search_utils.py cleaned_arxiv_corpus.csv ./
RUN python -c "from engine import SearchEngine; SearchEngine()"
# The Arabic translation model, at the exact version pinned in bonus/arabic.py
COPY bonus/ bonus/
COPY ltr/__init__.py ltr/data.py ltr/features.py ltr/
RUN python -c "from bonus.arabic import Translator; print(Translator().translate('\u0627\u0644\u062a\u0631\u062c\u0645\u0629'))"
# CLIP for the picture search, pinned in bonus/images.py
RUN python -c "from bonus.images import load_clip; print(load_clip().encode('bar chart').shape)"
ENV HF_HUB_OFFLINE=1

COPY . .

EXPOSE 8501
HEALTHCHECK --interval=10s --timeout=5s --start-period=60s --retries=6 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8501/_stcore/health')"
CMD ["streamlit", "run", "app.py", "--server.address=0.0.0.0", "--server.port=8501", "--server.headless=true", "--browser.gatherUsageStats=false"]
