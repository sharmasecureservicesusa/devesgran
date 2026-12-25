import os
import tempfile
import uuid
import zipfile

import boto3
import cv2
import runpod
import torch
from basicsr.archs.rrdbnet_arch import RRDBNet
from dotenv import load_dotenv
from realesrgan import RealESRGANer
from runpod.serverless.utils import rp_download
from runpod.serverless.utils.rp_upload import files, upload_file_to_bucket
from runpod.serverless.utils.rp_validator import validate

from rp_schemas import INPUT_SCHEMA

load_dotenv()

_s3_client = None


def get_s3_client():
    global _s3_client
    if _s3_client is not None:
        return _s3_client
    hostname = os.environ.get("S3_ENDPOINT_HOST", "ewr1.vultrobjects.com")
    secret_key = os.environ.get("RUNPOD_SECRET_S3_SECRET_KEY")
    access_key = os.environ.get("RUNPOD_SECRET_S3_ACCESS_KEY")
    if not secret_key or not access_key:
        return None
    session = boto3.session.Session()
    _s3_client = session.client(
        "s3",
        region_name=hostname.split(".")[0],
        endpoint_url=f"https://{hostname}",
        aws_access_key_id=access_key,
        aws_secret_access_key=secret_key,
    )
    return _s3_client


def is_image_file(filename):
    lower = filename.lower()
    return any(lower.endswith(ext) for ext in (".png", ".jpg", ".jpeg", ".bmp", ".tiff"))


def build_model(model_name):
    if model_name == "RealESRGAN_x4plus":
        return RRDBNet(num_in_ch=3, num_out_ch=3, num_feat=64, num_block=23, num_grow_ch=32, scale=4), 4
    if model_name == "RealESRNet_x4plus":
        return RRDBNet(num_in_ch=3, num_out_ch=3, num_feat=64, num_block=23, num_grow_ch=32, scale=4), 4
    if model_name == "RealESRGAN_x4plus_anime_6B":
        return RRDBNet(num_in_ch=3, num_out_ch=3, num_feat=64, num_block=6, num_grow_ch=32, scale=4), 4
    if model_name == "RealESRGAN_x2plus":
        return RRDBNet(num_in_ch=3, num_out_ch=3, num_feat=64, num_block=23, num_grow_ch=32, scale=2), 2
    raise ValueError(f"Unsupported model: {model_name}")


def process_image(upsampler, validated_input, image_path, output_dir):
    img = cv2.imread(image_path, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise ValueError(f"Failed to read image: {image_path}")
    img_mode = "RGBA" if len(img.shape) == 3 and img.shape[2] == 4 else None

    output, _ = upsampler.enhance(img, outscale=validated_input["scale"])
    imgname, extension = os.path.splitext(os.path.basename(image_path))
    extension = extension.lstrip(".") or "png"
    if len(imgname) > 100:
        imgname = str(uuid.uuid4())
    if img_mode == "RGBA":
        extension = "png"

    os.makedirs(output_dir, exist_ok=True)
    save_path = os.path.join(output_dir, f"{imgname}.{extension}")
    cv2.imwrite(save_path, output)
    return save_path


def handler(job):
    job_input = job["input"]
    validation = validate(job_input, INPUT_SCHEMA)
    if "errors" in validation:
        return {"errors": validation["errors"]}

    validated_input = validation["validated_input"]
    output_type = validated_input.get("output_type", "individual")
    remote_file = rp_download.file(validated_input["data_url"])
    data_path = remote_file["file_path"]
    job_id = job["id"]

    weights_dir = os.environ.get("WEIGHTS_DIR", "/weights")
    model, netscale = build_model(validated_input["model"])
    use_half = torch.cuda.is_available()
    upsampler = RealESRGANer(
        scale=netscale,
        model_path=os.path.join(weights_dir, f'{validated_input["model"]}.pth'),
        dni_weight=None,
        model=model,
        tile=validated_input["tile"],
        tile_pad=validated_input["tile_pad"],
        pre_pad=validated_input["pre_pad"],
        half=use_half,
        gpu_id=0 if torch.cuda.is_available() else None,
    )

    with tempfile.TemporaryDirectory() as temp_dir:
        out_dir = os.path.join(temp_dir, "upscaled")
        result_paths = []
        if zipfile.is_zipfile(data_path):
            extract_dir = os.path.join(temp_dir, "extracted")
            os.makedirs(extract_dir, exist_ok=True)
            with zipfile.ZipFile(data_path, "r") as zip_ref:
                for member in zip_ref.namelist():
                    if member.startswith("/") or ".." in member.split("/"):
                        continue
                    zip_ref.extract(member, extract_dir)
            for root_dir, _, filenames in os.walk(extract_dir):
                for filename in filenames:
                    if not filename.startswith("__MACOSX") and is_image_file(filename):
                        result_paths.append(
                            process_image(upsampler, validated_input, os.path.join(root_dir, filename), out_dir)
                        )
        else:
            result_paths.append(process_image(upsampler, validated_input, data_path, out_dir))

        if output_type == "zip":
            zip_filename = os.path.join(temp_dir, f"{job_id}_output.zip")
            with zipfile.ZipFile(zip_filename, "w") as zipf:
                for local_path in result_paths:
                    zipf.write(local_path, arcname=os.path.basename(local_path))
            return [upload_file_to_bucket(f"{job_id}_output.zip", zip_filename)]

        presigned_urls = []
        s3 = get_s3_client()
        bucket = os.environ.get("S3_BUCKET", "devtest")
        for local_path in result_paths:
            key = os.path.basename(local_path)
            if s3 is not None:
                with open(local_path, "rb") as f:
                    s3.put_object(Bucket=bucket, Key=key, Body=f, ACL="private")
            image_urls = files(job_id, [local_path])
            presigned_urls.extend(image_urls)
        return presigned_urls


if __name__ == "__main__":
    runpod.serverless.start({"handler": handler})
