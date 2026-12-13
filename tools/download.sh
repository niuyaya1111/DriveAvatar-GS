#!/usr/bin/env bash
set -e
cd "$(dirname "$0")/.."
source env.sh
mkdir -p data weights/segformer runs logs
set -e
for part in config.json preprocessor_config.json pytorch_model.bin; do
curl --retry 3 -fsSL "https://huggingface.co/nvidia/segformer-b0-finetuned-cityscapes-1024-1024/resolve/main/$part" -o weights/segformer/$part
done
curl --retry 3 -fsSL "https://download.pytorch.org/models/ssdlite320_mobilenet_v3_large_coco-a79551df.pth" -o weights/ssd.pth
ls -lh weights/*
curl -fsSL --retry 3 https://raw.githubusercontent.com/KhronosGroup/glTF-Sample-Assets/main/Models/CesiumMan/glTF-Binary/CesiumMan.glb -o weights/CesiumMan.glb
set -e
cd data
base=https://s3.eu-central-1.amazonaws.com/avg-projects/KITTI-360/
for part in a1d81d9f7fc7195c937f9ad12e2a2c66441ecb4e/download_2d_perspective.zip 384509ed5413ccc81328cf8c55cc6af078b8c444/calibration.zip 89a6bae3c8a6f789e12de4807fc1e8fdcf182cf4/data_poses.zip; do
curl -fsSL --retry 3 "$base$part" -o "${part##*/}"
unzip -oq "${part##*/}"
done
[ -s semantic.zip ] && unzip -Z -1 semantic.zip >/dev/null 2>&1 || curl -fSL --retry 4 -C - "${base}ed180d24c0a144f2f1ac71c2c655a3e986517ed8/data_2d_semantics.zip" -o semantic.zip

cd ..
python tools/fetch.py 0:250:100 3:20:100 5:100:100 2:4391:100
python src/real.py fetch
