"""Serve a paused model snapshot to the HDD in bounded chunks with a precomputed digest."""
import hashlib
import json

import torch

import storage


class Writer:
    def __init__(self, socket=None):
        self.digest = hashlib.sha256()
        self.size = 0
        self.socket = socket

    def write(self, data):
        view = memoryview(data)
        self.size += len(view)
        self.digest.update(view)
        if self.socket is not None:
            for i in range(0, len(view), 1 << 20):
                self.socket.sendall(view[i:i+(1 << 20)])
        return len(view)

    def flush(self):
        pass


class StreamingArtifacts(storage.Artifacts):
    def __init__(self):
        self.pending = {}
        super().__init__()

    def publish_model(self, key, state):
        sink = Writer()
        torch.save(state, sink)
        name = sink.digest.hexdigest()
        with self.lock:
            assert key not in self.pending
            self.hashes[key] = name
            self.pending[key] = (state, sink.size, name)
        return name

    def release_model(self, key):
        with self.lock:
            del self.pending[key]

    def serve(self):
        while True:
            conn, _ = self.server.accept()
            with conn:
                try:
                    key = conn.makefile('rb').readline(1024).decode().strip()
                    with self.lock:
                        packet = self.pending.get(key)
                        if packet is None:
                            raw = json.dumps(self.hashes).encode() if key == 'list' else self.values[key]
                    if packet is None:
                        conn.sendall(len(raw).to_bytes(8, 'little'))
                        conn.sendall(raw)
                    else:
                        state, size, digest = packet
                        conn.sendall(size.to_bytes(8, 'little'))
                        sink = Writer(conn)
                        torch.save(state, sink)
                        assert sink.size == size and sink.digest.hexdigest() == digest
                except (BrokenPipeError, ConnectionResetError, KeyError):
                    continue
