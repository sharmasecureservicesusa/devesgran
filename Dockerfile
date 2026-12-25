FROM runpod/pytorch:2.4.0-py3.11-cuda12.4.1-devel-ubuntu22.04

SHELL ["/bin/bash", "-o", "pipefail", "-c"]
ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    WEIGHTS_DIR=/weights

WORKDIR /app

COPY builder/requirements.txt /tmp/requirements.txt
RUN python3 -m pip install --upgrade pip && \
    python3 -m pip install -r /tmp/requirements.txt && \
    rm -f /tmp/requirements.txt && \
    python3 -c 'import pathlib, sysconfig; p = pathlib.Path(sysconfig.get_paths()["purelib"]) / "basicsr/data/degradations.py"; s = p.read_text(); assert "functional_tensor" in s; p.write_text(s.replace("from torchvision.transforms.functional_tensor import rgb_to_grayscale", "from torchvision.transforms.functional import rgb_to_grayscale"))'

RUN mkdir -p /weights && \
    curl -fsSL -o /weights/RealESRGAN_x4plus.pth https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth && \
    curl -fsSL -o /weights/RealESRNet_x4plus.pth https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.1/RealESRNet_x4plus.pth && \
    curl -fsSL -o /weights/RealESRGAN_x4plus_anime_6B.pth https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.2.4/RealESRGAN_x4plus_anime_6B.pth && \
    curl -fsSL -o /weights/RealESRGAN_x2plus.pth https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.1/RealESRGAN_x2plus.pth

COPY src/ /app/

RUN python3 -m compileall -q /app && \
    python3 -c 'import rp_handler, rp_schemas; print("devesgran imports ok")'

CMD ["python3", "-u", "/app/rp_handler.py"]
