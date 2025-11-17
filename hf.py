from huggingface_hub import snapshot_download
path = snapshot_download("BAAI/bge-base-en-v1.5")
print(path)
