# W5-02 dense split on GB10

Use the S1-c and HC-FP8 parent on vLLM 0.1.dev26393+gf247de72b. Stop the service and run `bash apply.sh` from this folder. It verifies the installed module before and after the patch and accepts an already-patched installation.

Start the parent's command with `W5_DENSE_SPLIT=128` and `MBX_DEPTH_SYNCFREE=1`. Keep the DeepGEMM dense backend eligible. Each eligible block-FP8 dense layer retains its DeepGEMM weights and a private Humming W8A16 pack. A custom op selects Humming for M ≤ 128 and DeepGEMM for M > 128 from tensor dimensions. CUDA graph replay uses the branch captured for that shape. The enable switch is read at process start.

On the parent with 160 eligible layers, box 64404791 logged all 16 full decode captures from M=8 through 128, Humming at M=24/32/64, and DeepGEMM at 136 and above. The default piecewise capture set also included M=1/2/4. The number of eligible layers can change with drafter quantization. Capture both the registration count and the shape-dispatch logs for the new stack.

For rollback, stop the server, change to the Python site-packages directory, run `git apply -R /path/to/split128.diff`, and verify `before.sha256` there.
