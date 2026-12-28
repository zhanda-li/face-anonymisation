import io
import time

import requests


URL = 'https://www.kaggle.com/api/v1/datasets/download/hereisburak/pins-face-recognition'
BLOCK = 512 * 1024


class RemoteZip(io.RawIOBase):
    def __init__(self):
        self.session = requests.Session()
        self.position = 0
        self.cache = {}
        self.endpoint = URL
        response = self.request(0, 0)
        self.size = int(response.headers['Content-Range'].rsplit('/', 1)[1])
        self.endpoint = response.url

    def request(self, first, last):
        for attempt in range(7):
            try:
                response = self.session.get(self.endpoint, headers={'Range': f'bytes={first}-{last}'},
                                            timeout=(12, 25))
                prefix = f'bytes {first}-{last}/'
                if response.status_code == 206 and response.headers.get('Content-Range', '').startswith(prefix):
                    if len(response.content) == last - first + 1:
                        return response
                raise ValueError(f'Unexpected HTTP status {response.status_code} or range length')
            except (ValueError, requests.RequestException):
                if attempt == 6:
                    raise RuntimeError(f'Failed to read archive bytes {first}-{last}') from None
                time.sleep(attempt * 0.3)

    def seekable(self):
        return True

    def seek(self, offset, whence=0):
        self.position = (0, self.position, self.size)[whence] + offset
        return self.position

    def tell(self):
        return self.position

    def read(self, count=-1):
        remaining = self.size - self.position
        count = remaining if count < 0 else min(remaining, count)
        chunks = []
        while count > 0:
            idx, offset = divmod(self.position, BLOCK)
            if idx not in self.cache:
                start = idx * BLOCK
                self.cache[idx] = self.request(start, min(self.size, start + BLOCK) - 1).content
            block = self.cache[idx][offset:offset + count]
            chunks.append(block)
            self.position += len(block)
            count -= len(block)
        return b''.join(chunks)

