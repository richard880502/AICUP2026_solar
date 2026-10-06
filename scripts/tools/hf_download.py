"""Resumable Hugging Face snapshot download (re-run the same command to continue after an interruption).

    HF_HOME=/tmp2/richard/hf_cache python scripts/tools/hf_download.py Qwen/Qwen3-VL-30B-A3B-Instruct-FP8 /tmp2/share_data/Qwen3-VL-30B-A3B-Instruct-FP8
Bandwidth from this box to the HF CDN was measured at ~1.5 MB/s in total, so extra workers do not help.
"""
import sys

from huggingface_hub import snapshot_download

repo, dest = sys.argv[1], sys.argv[2]
path = snapshot_download(repo, local_dir=dest, max_workers=4)
print("DONE", path)
