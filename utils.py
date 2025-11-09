# utils.py
import tempfile
import os

def save_bytes_to_tempfile(data_bytes, suffix=".wav"):
    fd, path = tempfile.mkstemp(suffix=suffix)
    with os.fdopen(fd, "wb") as f:
        f.write(data_bytes)
    return path
