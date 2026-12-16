"""How long communication takes on each kind of link, and why lossless matters.

Links, roughly from fastest to slowest per GPU: NVLink inside a server or an
NVL72 rack, then the network between servers (InfiniBand or Ethernet). The
same message takes ~20x longer over a 400 Gb/s network card than over
Hopper-generation NVLink, which is why chatty splits (tensor parallelism)
stay on NVLink and lighter ones (pipeline, expert) cross the network.

Also a toy model of link-level flow control: with credits, a sender never
transmits more than the receiver has room for, so nothing is dropped; a
plain queue that overflows drops packets that must be resent.
"""

from __future__ import annotations

# Per-GPU, one direction, bytes/s. NVLink figures from NVIDIA (H100/H200:
# 900 GB/s; Blackwell: 1.8 TB/s); NICs: 400 and 800 Gb/s.
LINKS = {
    "nvlink_hopper": 900e9,
    "nvlink_blackwell": 1.8e12,
    "nic_400g": 400e9 / 8,
    "nic_800g": 800e9 / 8,
}


def transfer_seconds(nbytes: float, bandwidth: float, latency_s: float = 0.0) -> float:
    """Time to send `nbytes` over a link: fixed latency plus size ÷ bandwidth."""
    if nbytes < 0 or bandwidth <= 0 or latency_s < 0:
        raise ValueError("bad inputs")
    return latency_s + nbytes / bandwidth


def ring_allreduce_seconds(nbytes: float, n: int, bandwidth: float) -> float:
    """Bandwidth term of a ring all-reduce of `nbytes` across n GPUs: 2(n-1)/n · bytes ÷ bw."""
    if n < 1:
        raise ValueError("n must be at least 1")
    if n == 1:
        return 0.0
    return 2 * (n - 1) / n * nbytes / bandwidth


def tp_comm_seconds_per_step(hidden: int, layers: int, tokens: int, n: int, bandwidth: float,
                             bytes_per_value: float = 2) -> float:
    """Tensor-parallel communication per forward step: 2 all-reduces per layer.

    Each all-reduce moves the step's activations: tokens × hidden × bytes.
    """
    msg = tokens * hidden * bytes_per_value
    return 2 * layers * ring_allreduce_seconds(msg, n, bandwidth)


def credit_flow(packets: int, buffer: int, drain_per_tick: int) -> tuple[int, int]:
    """Credit-based (lossless) link. Returns (ticks to deliver all, packets dropped).

    The sender holds `buffer` credits and sends one packet per credit; the
    receiver returns a credit for each packet it drains.
    """
    if packets < 0 or buffer < 1 or drain_per_tick < 1:
        raise ValueError("bad inputs")
    sent = delivered = in_buffer = ticks = 0
    credits = buffer
    while delivered < packets:
        ticks += 1
        burst = min(credits, packets - sent)        # never send without room
        sent += burst; in_buffer += burst; credits -= burst
        drained = min(drain_per_tick, in_buffer)
        in_buffer -= drained; delivered += drained; credits += drained
    return ticks, 0


def drop_tail(packets: int, buffer: int, drain_per_tick: int, send_per_tick: int) -> int:
    """Lossy link: the sender blasts `send_per_tick`; overflow is dropped. Returns drops (first pass)."""
    if min(buffer, drain_per_tick, send_per_tick) < 1 or packets < 0:
        raise ValueError("bad inputs")
    sent = dropped = in_buffer = 0
    while sent < packets:
        burst = min(send_per_tick, packets - sent)
        sent += burst
        accepted = min(burst, buffer - in_buffer)
        dropped += burst - accepted
        in_buffer += accepted
        in_buffer -= min(drain_per_tick, in_buffer)
    return dropped
