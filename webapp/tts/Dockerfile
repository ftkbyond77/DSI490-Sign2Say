# ThaiSLM tts service — speech v4 (models/Speech-model-v4-TTS, mounted read-only; v3 works too): the fine-tuned ThonburianTTS (F5-TTS) voice on an NVIDIA GPU
# (docker-compose-override/gpu.yml reserves one and selects this file; ./start.sh adds it automatically when Docker can reach an NVIDIA GPU),
# with MMS-TTS Thai (VITS, CPU, baked in) as the fallback voice when a GPU request fails. Machines without an NVIDIA GPU (Macs, ARM, CPU-only)
# build webapp/tts/Dockerfile.cpu instead (same app, same MMS voice, native on any architecture).
FROM pytorch/pytorch:2.7.0-cuda12.8-cudnn9-runtime
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 HF_HOME=/app/hf SPEECH_MODEL=/app/speech-model
RUN apt-get update && apt-get install -y --no-install-recommends curl libsndfile1 ffmpeg && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY webapp/tts/requirements.txt /app/requirements.txt
# torch / torchaudio / numpy stay as shipped in the image (constraints) — f5-tts' own dependency list would replace them
# … and so do the pinned Hugging Face packages of requirements.txt (the later installs may not move them)
RUN pip freeze | grep -E '^(torch|torchaudio|numpy)==' > /tmp/c.txt \
 && grep -E '^(transformers|huggingface_hub|tokenizers)==' /app/requirements.txt | tr -d '\r' >> /tmp/c.txt \
 && pip install -c /tmp/c.txt -r /app/requirements.txt \
 && pip install --no-deps f5-tts==1.1.22 \
 && pip install -c /tmp/c.txt accelerate click datasets ema_pytorch matplotlib pydub pypinyin rjieba torchdiffeq vocos wandb x_transformers \
    cached_path unidecode hydra-core tomli safetensors librosa pythainlp
# voices baked into the image: Vocos vocoder and MMS-TTS Thai (fallback)
RUN python -c "from vocos import Vocos; Vocos.from_pretrained('charactr/vocos-mel-24khz')" \
 && python -c "from transformers import AutoTokenizer, VitsModel; AutoTokenizer.from_pretrained('facebook/mms-tts-tha'); VitsModel.from_pretrained('facebook/mms-tts-tha')"
# latency opt3: a C compiler for Triton (torch.compile of the DiT, app.py SPEECH_COMPILE) — its own layer after the large ones, so they stay cached
RUN apt-get update && apt-get install -y --no-install-recommends gcc libc6-dev && rm -rf /var/lib/apt/lists/*
COPY modules/__init__.py modules/tts.py modules/utils.py modules/model_sync.py /app/modules/
COPY webapp/tts/app.py webapp/tts/text_emotion.py webapp/tts/openai_voice.py /app/
# emotion voice mix (TTS-Lab/emo_ref): per-emotion method + 16 reference clips from THAI-SER (CC BY-SA 4.0, airesearch/thai-ser); SPEECH_MIX=0 turns it off
# (.dockerignore lets only those files through; the folder is copied as a whole so a fresh clone without the local-only clips still builds)
COPY TTS-Lab/emo_ref /app/mix
ENV SPEECH_MIX_DIR=/app/mix
EXPOSE 8001
# ready = model copied/verified on the cache volume, loaded and warmed (/health/live answers from the first second)
HEALTHCHECK --interval=20s --timeout=5s --start-period=240s --start-interval=2s CMD curl -fs http://localhost:8001/health/ready || exit 1
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8001", "--workers", "1"]
