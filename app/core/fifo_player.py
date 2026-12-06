import queue
import threading
from typing import Callable, Iterator
import numpy as np
import sounddevice as sd

_END_OF_STREAM = object()


class RAMOnlyFIFOPlayer:
    """
    Producer-Consumer RAM-Only FIFO Jitter Buffer dengan 11ms Linear Crossfade
    dan Zero-Fill Memory Wipe setelah audio diputar.
    """

    def __init__(
        self,
        sample_rate: int = 44100,
        overlap_ms: int = 11,
        max_chunks: int = 128,
        preroll_chunks: int = 128,
    ):
        self.sample_rate = sample_rate
        self.overlap_samples = int(round(sample_rate * (overlap_ms / 1000.0)))
        self.max_chunks = max_chunks
        self.preroll_chunks = preroll_chunks

    def _producer_worker(self, chunk_decoder_iter: Iterator[np.ndarray], pcm_queue: queue.Queue, error_box: list):
        try:
            for pcm_chunk in chunk_decoder_iter:
                audio = np.asarray(pcm_chunk, dtype=np.float32).reshape(-1)
                pcm_queue.put(audio)
        except Exception as exc:
            error_box.append(exc)
        finally:
            pcm_queue.put(_END_OF_STREAM)

    def play_stream(
        self,
        chunk_decoder_iter: Iterator[np.ndarray],
        on_status: Callable[[str], None] | None = None,
    ):
        pcm_queue: queue.Queue = queue.Queue(maxsize=self.max_chunks)
        error_box: list = []

        producer = threading.Thread(
            target=self._producer_worker,
            args=(chunk_decoder_iter, pcm_queue, error_box),
            daemon=True,
        )
        producer.start()

        initial_items: list[np.ndarray] = []
        while len(initial_items) < self.preroll_chunks:
            item = pcm_queue.get()
            if item is _END_OF_STREAM:
                break
            initial_items.append(item)
            if on_status:
                on_status(f"Buffering ke RAM: {len(initial_items)} chunk siap...")

        if error_box:
            raise error_box[0]
        if not initial_items:
            return

        if on_status:
            on_status("Memutar seluruh lagu dari RAM-only FIFO...")

        prev_tail: np.ndarray | None = None
        ov = self.overlap_samples

        def _play_chunk_buffer(buf: np.ndarray, stream: sd.OutputStream):
            nonlocal prev_tail
            if prev_tail is not None and ov > 0 and len(buf) > ov and len(prev_tail) == ov:
                fade_in = np.linspace(0.0, 1.0, ov, dtype=np.float32)
                fade_out = 1.0 - fade_in
                blended = (prev_tail * fade_out) + (buf[:ov] * fade_in)
                stream.write(blended.reshape(-1, 1))
                prev_tail.fill(0)

                body = buf[ov:-ov] if len(buf) > 2 * ov else buf[ov:]
                if len(body) > 0:
                    stream.write(body.reshape(-1, 1))

                prev_tail = buf[-ov:].copy() if len(buf) > 2 * ov else None
            else:
                if ov > 0 and len(buf) > ov:
                    stream.write(buf[:-ov].reshape(-1, 1))
                    prev_tail = buf[-ov:].copy()
                else:
                    stream.write(buf.reshape(-1, 1))
                    prev_tail = None

            buf.fill(0)

        with sd.OutputStream(samplerate=self.sample_rate, channels=1, dtype="float32") as stream:
            for chunk in initial_items:
                _play_chunk_buffer(chunk, stream)

            while True:
                item = pcm_queue.get()
                if item is _END_OF_STREAM:
                    break
                _play_chunk_buffer(item, stream)

            if prev_tail is not None:
                stream.write(prev_tail.reshape(-1, 1))
                prev_tail.fill(0)

        producer.join()
        if error_box:
            raise error_box[0]

        if on_status:
            on_status("Pemutaran selesai & buffer RAM dibersihkan.")