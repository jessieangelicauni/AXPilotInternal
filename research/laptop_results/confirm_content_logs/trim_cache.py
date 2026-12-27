"""Tells Linux it may forget cached model files that are not in use, so that Windows keeps more free memory. Changes no file."""
import glob, os, time
while True:
    for f in glob.glob(os.path.expanduser("~/.cache/huggingface/hub/models--*/blobs/*")) + glob.glob("runs/cut_models/**/*.safetensors", recursive=True):
        try:
            if os.path.getsize(f) > 5e7:
                d = os.open(f, os.O_RDONLY); os.posix_fadvise(d, 0, 0, os.POSIX_FADV_DONTNEED); os.close(d)
        except OSError:
            pass
    time.sleep(15)
