# Pinned to the exact stack the gate was verified on. transformers 5.x breaks
# HHEM's remote modelling code (all_tied_weights_keys) — stay on 4.x. torch is
# the cu130 wheel for the RTX 4090 host; inference is GPU-only by design.
FROM python:3.12-slim

RUN pip install --no-cache-dir \
      --extra-index-url https://download.pytorch.org/whl/cu130 \
      torch==2.13.0 \
      "transformers==4.57.6" \
      safetensors sentencepiece

WORKDIR /srv
COPY server/hhem_service.py /srv/hhem_service.py

# HHEM shares slim leftover VRAM with the generation model; expandable segments
# avoid fragmentation OOM on its ~220MB bf16 footprint.
ENV PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
EXPOSE 8012
CMD ["python3", "/srv/hhem_service.py"]
