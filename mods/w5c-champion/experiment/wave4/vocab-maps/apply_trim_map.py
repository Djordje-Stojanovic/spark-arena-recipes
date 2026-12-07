#!/usr/bin/env python3
"""Let the S1-c drafter head load a W4-14 frequency map (S1_TRIM_MAP=/patches/trim-64k.json).

  bash /patches/apply.sh S1-c "$site" && (cd "$site" && sha256sum --check /patches/replay.sha256)
  python3 apply_trim_map.py "$site"          # after the S1-c replay check; run it twice, it stays put
  python3 apply_trim_map.py --selftest

Without S1_TRIM_MAP the drafter keeps today's map (BPE 0..98,027 + the 276 tail rows), so S1-c
reproduces unchanged. With it, the drafter head holds exactly the map's d2t_ids; the target
verifier keeps all 248,320 BF16 rows, so output stays lossless. The edited file no longer matches
replay.sha256: check that manifest before this step, not after.
"""
import sys
import textwrap
from pathlib import Path

REL = "vllm/v1/worker/gpu/spec_decode/dflash/utils.py"
OLD = """\
                trim_n,spec_start,n_bpe=98304,248044,98028
                d2t_ids = torch.cat([
                    torch.arange(0, n_bpe, dtype=torch.long, device=raw_target_head.weight.device),
                    torch.arange(spec_start, full_v, dtype=torch.long, device=raw_target_head.weight.device),
                ])
"""
NEW = """\
                trim_n,spec_start,n_bpe=98304,248044,98028
                _s1_map=__import__('os').environ.get('S1_TRIM_MAP')  # W4-14 frequency map (d2t_ids)
                if _s1_map:
                    import json as _json
                    _ids=_json.load(open(_s1_map))['d2t_ids']
                    assert len(_ids)==len(set(_ids)) and min(_ids)>=0 and max(_ids)<full_v and set(range(spec_start,full_v))<=set(_ids)
                    trim_n=len(_ids); n_bpe=trim_n-(full_v-spec_start)
                    d2t_ids=torch.tensor(sorted(_ids),dtype=torch.long,device=raw_target_head.weight.device)
                else:
                    d2t_ids = torch.cat([
                        torch.arange(0, n_bpe, dtype=torch.long, device=raw_target_head.weight.device),
                        torch.arange(spec_start, full_v, dtype=torch.long, device=raw_target_head.weight.device),
                    ])
"""


def apply(text):
    if NEW in text:
        return text, "already applied"
    if text.count(OLD) != 1:
        raise SystemExit("S1-c trim block not found once: apply the S1-c patches (apply.sh) first")
    return text.replace(OLD, NEW), "applied"


def main(site):
    p = Path(site) / REL
    text, state = apply(p.read_text())
    if state == "applied":
        p.write_text(text)
    print(f"{state}: {p}")


def selftest():
    here = Path(__file__).resolve().parents[2] / "wave3/patches/trim.diff"
    lines = here.read_text().splitlines()
    i = next(k for k, l in enumerate(lines) if l.startswith("+                trim_n,spec_start,n_bpe"))
    block = "\n".join(l[1:] for l in lines[i:i + 5]) + "\n"
    assert block == OLD, "trim.diff no longer matches OLD"
    once, s1 = apply("x\n" + OLD + "y\n")
    twice, s2 = apply(once)
    assert (s1, s2) == ("applied", "already applied") and once == twice
    wrapped = "def f(torch, full_v, raw_target_head):\n" + textwrap.indent(textwrap.dedent(NEW), "    ") + "    return trim_n, n_bpe, d2t_ids\n"
    compile(wrapped, "trim_map", "exec")
    print("selftest ok")


if __name__ == "__main__":
    selftest() if sys.argv[1:] == ["--selftest"] else main(sys.argv[1])
