"""The smallest kernel launched with programmatic dependent launch (PDL), in Triton.

The launch floor (perf.launch_floor_us) is one tiny kernel timed through the bench recipe:
no operator with a kernel can take less, so a median below it means the timing is broken.
That holds for kernels launched the ordinary way. A kernel launched with PDL may start
before the kernel ahead of it (the L2 flush) has finished and only wait for it inside: its
launch overlaps that kernel, and it can take less than the ordinary floor. SGLang's
rmsnorm is one: FlashInfer turns PDL on by default on Hopper (sgl_kernel.rmsnorm,
`enable_pdl`: "If None, will be automatically enabled on Hopper architecture"), and on
H20-3e some of its small cases measured 1.5 - 1.8 us against an ordinary floor of 2.26 us.

So the floor for such kernels is this kernel timed the same way: launched with PDL, it
waits for the kernel ahead (`gdc_wait`) before touching memory, as a correct PDL kernel
must, then does what the ordinary floor kernel does (one element, read and written).

Written after Triton's own tutorial (python/tutorials/11-programmatic-dependent-launch.py):
`launch_pdl=True` at launch, `tl.extra.cuda.gdc_wait()` in the kernel, and PDL only on
devices of compute capability 9 or newer.
"""

from __future__ import annotations

from collections.abc import Callable

import torch
import triton
import triton.language as tl


@triton.jit
def _pdl_noop(x_ptr):
    tl.extra.cuda.gdc_wait()  # the kernel ahead has finished; its writes are visible
    tl.store(x_ptr, tl.load(x_ptr) + 1.0)


def pdl_noop(dev: torch.device) -> tuple[Callable[[], torch.Tensor], torch.Tensor]:
    """A callable that launches the kernel once with PDL, and the one-element tensor it adds
    1 to (zero to start with). The backend launches it once and checks the tensor before
    using it: a Triton or device that cannot launch with PDL raises or leaves it wrong."""
    tiny = torch.zeros(1, device=dev, dtype=torch.float32)

    def call() -> torch.Tensor:
        _pdl_noop[(1,)](tiny, launch_pdl=True)
        return tiny

    return call, tiny
