"""Download only public source data, with pinned hashes."""

import hashlib
import io
import zipfile

import requests
from core import D, O


def prepare():
    D.mkdir(exist_ok=True)
    O.mkdir(exist_ok=True)
    for name, url, sha in [
        (
            "ai4i2020.csv",
            "601/ai4i+2020+predictive+maintenance+dataset",
            "dc6630cd9b1f0f853922fad78a1b6436570d3f1ec863f1dd5c4340ac56bc8a8e",
        ),
        (
            "h.zip",
            "447/condition+monitoring+of+hydraulic+systems",
            "24128aad2ee45eea7e6b63ebbd9992cdf25d0483a2cebefbfc13bc69079af1f2",
        ),
    ]:
        path = D / name
        if not path.exists():
            r = requests.get(
                "https://archive.ics.uci.edu/static/public/" + url + ".zip", timeout=240
            )
            r.raise_for_status()
            buf = (
                r.content
                if name.endswith("zip")
                else zipfile.ZipFile(io.BytesIO(r.content)).read(name)
            )
            if hashlib.sha256(buf).hexdigest() != sha:
                raise ValueError("Source changed: " + name)
            path.write_bytes(buf)
        assert hashlib.sha256(path.read_bytes()).hexdigest() == sha
        print("OK", name)


if __name__ == "__main__":
    prepare()
