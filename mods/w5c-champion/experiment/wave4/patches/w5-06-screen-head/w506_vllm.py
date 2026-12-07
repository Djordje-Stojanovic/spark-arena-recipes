"""W5-06 vLLM runtime wrapper: SM121a screened verify lm_head (Q3 g64 default, plus Q2 g32 & Q4 g64)."""
import ctypes
import os
import time
import torch
import torch.nn.functional as F

_DIR = os.path.dirname(os.path.abspath(__file__))
LIB_Q2_PATH = os.path.join(_DIR, "libw506_screen_head.so")
LIB_V2_PATH = os.path.join(_DIR, "libw506_v2_q3_q4.so")


class W506ScreenHead:
    def __init__(
        self,
        weight: torch.Tensor,
        mode: str = "q3",
        keep: int = 20,
        delta: float | None = None,
        fallback_cap: int = 0,
    ):
        assert weight.is_cuda and weight.dtype == torch.bfloat16 and weight.dim() == 2
        assert weight.shape[1] == 2048 and weight.shape[0] % 4 == 0
        self.mode = mode.lower()
        assert self.mode in ("q2", "q3", "q4"), f"Unsupported W5_SCREEN_MODE={mode}"
        self.weight = weight.contiguous()
        self.V = int(self.weight.shape[0])
        self.keep = int(keep)
        if delta is None:
            delta = {"q2": 6.0, "q3": 4.0, "q4": 2.5}[self.mode]
        self.delta = float(delta)
        self.fallback_cap = int(fallback_cap)
        self.hits = 0
        self.fallbacks = 0
        self.cap_fallbacks = 0

        n_tiles = (self.V + 31) // 32
        dev = self.weight.device
        st = torch.cuda.current_stream().cuda_stream
        torch.cuda.synchronize()
        t0 = time.time()

        if self.mode == "q2":
            self.lib = ctypes.CDLL(LIB_Q2_PATH)
            self.lib.w506_scratch_bytes.restype = ctypes.c_int64
            self.lib.w506_pack_proxy.argtypes = [
                ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ]
            self.lib.w506_pack_proxy.restype = ctypes.c_int
            self.lib.w506_screen_head_forward.argtypes = [
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_float,
                ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
            ]
            self.lib.w506_screen_head_forward.restype = ctypes.c_int
            self.lib.w506_read_stats.argtypes = [
                ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_uint32),
            ]
            self.wq = torch.empty(n_tiles * 32 * 32 * 16, dtype=torch.uint8, device=dev)
            self.sc = torch.empty(n_tiles * 32 * 32 * 4, dtype=torch.uint8, device=dev)
            self.scratch = torch.zeros(self.lib.w506_scratch_bytes(), dtype=torch.uint8, device=dev)
            rc = self.lib.w506_pack_proxy(self.weight.data_ptr(), self.V, self.wq.data_ptr(), self.sc.data_ptr(), st)
            mb = (self.wq.numel() + self.sc.numel()) / 1e6
        else:
            self.lib = ctypes.CDLL(LIB_V2_PATH)
            self.lib.v2_scratch_bytes.restype = ctypes.c_int64
            self.scratch = torch.zeros(self.lib.v2_scratch_bytes(), dtype=torch.uint8, device=dev)
            if self.mode == "q3":
                self.lib.v2_pack_q3.argtypes = [
                    ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                ]
                self.lib.v2_pack_q3.restype = ctypes.c_int
                self.lib.v2_forward_q3.argtypes = [
                    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                    ctypes.c_float, ctypes.c_int, ctypes.c_void_p,
                ]
                self.lib.v2_forward_q3.restype = ctypes.c_int
                self.wq_lo = torch.empty(n_tiles * 32 * 32 * 16, dtype=torch.uint8, device=dev)
                self.wq_hi = torch.empty(n_tiles * 32 * 32 * 8, dtype=torch.uint8, device=dev)
                self.sc = torch.empty(n_tiles * 32 * 32 * 2, dtype=torch.uint8, device=dev)
                rc = self.lib.v2_pack_q3(
                    self.weight.data_ptr(), self.V, self.wq_lo.data_ptr(), self.wq_hi.data_ptr(), self.sc.data_ptr(), st
                )
                mb = (self.wq_lo.numel() + self.wq_hi.numel() + self.sc.numel()) / 1e6
            else:
                self.lib.v2_pack_q4.argtypes = [
                    ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                ]
                self.lib.v2_pack_q4.restype = ctypes.c_int
                self.lib.v2_forward_q4.argtypes = [
                    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                    ctypes.c_float, ctypes.c_int, ctypes.c_void_p,
                ]
                self.lib.v2_forward_q4.restype = ctypes.c_int
                self.wq4 = torch.empty(n_tiles * 32 * 2 * 32 * 16, dtype=torch.uint8, device=dev)
                self.sc = torch.empty(n_tiles * 32 * 32 * 2, dtype=torch.uint8, device=dev)
                rc = self.lib.v2_pack_q4(self.weight.data_ptr(), self.V, self.wq4.data_ptr(), self.sc.data_ptr(), st)
                mb = (self.wq4.numel() + self.sc.numel()) / 1e6

        torch.cuda.synchronize()
        if rc != 0:
            raise RuntimeError(f"W5-06 pack ({self.mode}) failed with rc={rc}")
        dt_ms = (time.time() - t0) * 1000.0
        print(
            f"[W5-06] ACTIVE ({self.mode.upper()}): packed proxy for lm_head {tuple(self.weight.shape)} "
            f"in {dt_ms:.2f} ms ({mb:.2f} MB), keep={self.keep}, delta={self.delta}",
            flush=True,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xc = x if x.is_contiguous() else x.contiguous()
        out = torch.empty((xc.shape[0], self.V), dtype=torch.bfloat16, device=xc.device)
        st = torch.cuda.current_stream().cuda_stream
        if self.mode == "q2":
            rc = self.lib.w506_screen_head_forward(
                xc.data_ptr(), self.weight.data_ptr(), self.wq.data_ptr(), self.sc.data_ptr(),
                self.scratch.data_ptr(), out.data_ptr(),
                int(xc.shape[0]), self.V, self.keep, float(self.delta),
                1, 0, self.fallback_cap, st,
            )
            if rc != 0:
                raise RuntimeError(f"w506_screen_head_forward failed rc={rc}")
            if self.fallback_cap > 0:
                u, ab = ctypes.c_uint32(0), ctypes.c_uint32(0)
                self.lib.w506_read_stats(self.scratch.data_ptr(), ctypes.byref(u), ctypes.byref(ab))
                if ab.value != 0:
                    self.cap_fallbacks += 1
                    return F.linear(xc, self.weight)
        elif self.mode == "q3":
            rc = self.lib.v2_forward_q3(
                xc.data_ptr(), self.weight.data_ptr(), self.wq_lo.data_ptr(), self.wq_hi.data_ptr(),
                self.sc.data_ptr(), self.scratch.data_ptr(), out.data_ptr(),
                int(xc.shape[0]), self.V, self.keep, float(self.delta), 0, st,
            )
            if rc != 0:
                raise RuntimeError(f"v2_forward_q3 failed rc={rc}")
        else:
            rc = self.lib.v2_forward_q4(
                xc.data_ptr(), self.weight.data_ptr(), self.wq4.data_ptr(), self.sc.data_ptr(),
                self.scratch.data_ptr(), out.data_ptr(),
                int(xc.shape[0]), self.V, self.keep, float(self.delta), 0, st,
            )
            if rc != 0:
                raise RuntimeError(f"v2_forward_q4 failed rc={rc}")
        self.hits += 1
        return out


def find_lm_head_weight(model) -> torch.Tensor | None:
    for path in (
        ("lm_head", "weight"),
        ("language_model", "lm_head", "weight"),
    ):
        obj = model
        ok = True
        for attr in path:
            obj = getattr(obj, attr, None)
            if obj is None:
                ok = False
                break
        if (
            ok
            and isinstance(obj, torch.Tensor)
            and obj.dtype == torch.bfloat16
            and obj.dim() == 2
            and obj.shape[1] == 2048
        ):
            return obj
    return None
