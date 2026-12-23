"""Bounded retries for atomic replacement when Windows temporarily locks a file."""

import os
import time


# Mengulang rename atomik yang ditolak sementara oleh Windows tanpa menghapus checkpoint lama.
def replace_file(source, target, attempts=8):
    if type(attempts) is not int or attempts < 1:
        raise ValueError("attempts must be a positive integer")
    for attempt in range(attempts):
        try:
            os.replace(source, target)
            return
        except PermissionError as error:
            if (
                getattr(error, "winerror", None) not in (5, 32, 33)
                or attempt == attempts - 1
            ):
                raise
            time.sleep(min(0.05 * 2**attempt, 1.0))
