"""Read selected KITTI-360 rectified frames from official ZIP64 archives via HTTP Range."""

import io, zipfile, sys, time, concurrent.futures
from pathlib import Path
import requests

BASE = "https://s3.eu-central-1.amazonaws.com/avg-projects/KITTI-360/data_2d_raw/"


class Ranges(io.RawIOBase):
    def __init__(self, url):
        self.url = url
        self.client = requests.Session()
        self.pos = self.a = 0
        self.buf = b""
        self.size = int(self.get("-256").headers["Content-Range"].split("/")[-1])

    def get(self, r):
        for n in range(5):
            try:
                q = self.client.get(
                    self.url, headers={"Range": "bytes=" + r}, timeout=60, stream=True
                )
                if q.status_code != 206:
                    raise IOError(q.status_code)
                q.content
                return q
            except Exception:
                if n == 4:
                    raise
                time.sleep(2**n)

    def seek(self, n, whence=0):
        self.pos = [0, self.pos, self.size][whence] + n
        return self.pos

    def tell(self):
        return self.pos

    def read(self, n=-1):
        b = self.size if n < 0 else min(self.size, self.pos + n)
        if self.pos == b:
            return b""
        if not self.a <= self.pos <= b <= self.a + len(self.buf):
            self.a = (
                max(0, self.size - 4 * 1024**2)
                if self.pos > self.size - 4 * 1024**2
                else self.pos
            )
            end = min(self.size, max(b, self.a + 5 * 1024**2))
            self.buf = self.get(f"{self.a}-{end - 1}").content
        out = self.buf[self.pos - self.a : b - self.a]
        self.pos = b
        return out


def fetch(args):
    seq, cam, start, count = args
    name = f"2013_05_28_drive_{seq:04d}_sync_image_{cam:02d}.zip"
    dest = Path(f"data/{seq:02d}/{cam}")
    dest.mkdir(exist_ok=True, parents=True)
    with zipfile.ZipFile(Ranges(BASE + name)) as z:
        files = {
            int(Path(f.filename).stem): f
            for f in z.infolist()
            if f.filename.endswith(".png") and "data_rect" in f.filename
        }
        keys = sorted(files, key=lambda i: files[i].header_offset)
        print(name, len(keys), keys[:10], keys[-4:], flush=True)
        chosen = [files[i] for i in range(start, start + count)]
        for f in sorted(chosen, key=lambda x: x.header_offset):
            out = dest / Path(f.filename).name
            if not out.exists():
                buf = z.read(f)
                out.write_bytes(buf)
        print("done", dest, start, count, flush=True)


if __name__ == "__main__":
    tasks = [
        (int(s), c, int(i), int(n))
        for s, i, n in (x.split(":") for x in sys.argv[1:])
        for c in range(2)
    ]
    with concurrent.futures.ThreadPoolExecutor(4) as pool:
        list(pool.map(fetch, tasks))
