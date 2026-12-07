"""make-noobserve.py SITE: W5-07. With W5_NO_DEPTH_OBSERVE=1 the speculator skips mbx_depth.observe, the one blocking
GPU->CPU copy per draft+verify round (VLLM_GPU_SYNC_CHECK=warn names speculator.py:700). Unset: unchanged.
Writes noobserve.diff beside this file. Only for MBX_DEPTH_MODE=off: an adaptive depth policy needs observe."""
import difflib, hashlib, pathlib, sys
rel = 'vllm/v1/worker/gpu/spec_decode/speculator.py'
f = pathlib.Path(sys.argv[1]) / rel
src = f.read_text()
old = ('        if _mbx_depth is not None and _mbx_depth.D.on:  # MBX depth\n'
       '            _mbx_depth.observe(idx_mapping, num_sampled, num_rejected)\n')
new = ('        if _mbx_depth is not None and _mbx_depth.D.on and not _W5_NO_OBSERVE:  # MBX depth; W5-07 switch\n'
       '            _mbx_depth.observe(idx_mapping, num_sampled, num_rejected)\n')
anchor = 'class BaseSpeculator(ABC):\n'
assert src.count(old) == 1 and src.count(anchor) == 1, 'unexpected speculator.py'
out = src.replace(old, new).replace(anchor, '_W5_NO_OBSERVE = __import__("os").environ.get("W5_NO_DEPTH_OBSERVE") == "1"  # W5-07\n\n\n' + anchor)
compile(out, str(f), 'exec')
here = pathlib.Path(__file__).parent
(here / 'noobserve.diff').write_text(''.join(difflib.unified_diff(src.splitlines(True), out.splitlines(True), 'a/' + rel, 'b/' + rel)))
f.write_text(out)
sha = lambda s: hashlib.sha256(s.encode()).hexdigest()
(here / 'noobserve.sha256').write_text(f'{sha(src)}  before  {rel}\n{sha(out)}  after   {rel}\n')
print('noobserve applied', sha(src)[:16], '->', sha(out)[:16])
