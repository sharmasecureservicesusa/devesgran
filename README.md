# devesgran

Reconstructed and modernized source repository for `sharmasecureservicesusa/devesgran` (RunPod Serverless Real-ESRGAN upscaler worker).

## Key Improvements over legacy `latest`
- Upgraded base from Ubuntu 22.04 + CUDA 11.8 (multi-Python + Homebrew bloat) to `runpod/pytorch:2.4.0-py3.11-cuda12.4.1-devel-ubuntu22.04`.
- Fixed Python 3 runtime bugs in `src/rp_handler.py`:
  - Check validation errors before indexing `validated_input`.
  - Keep `TemporaryDirectory` open during zip extraction and add zip-slip path guard.
  - Replace invalid `raise "model not found"` with `raise ValueError(...)`.
  - Lazily initialize S3 client from `RUNPOD_SECRET_S3_ACCESS_KEY` / `RUNPOD_SECRET_S3_SECRET_KEY`.
- Patched `basicsr==1.4.2` import compatibility with modern `torchvision`.
