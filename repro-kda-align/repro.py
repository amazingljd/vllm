#!/usr/bin/env python3
"""Minimal reproduction: APC on (mamba align) vs off changes greedy output on Kimi Linear.

Two `vllm serve` runs (prefix caching off / on), one fixed-token request each.
Expected on vLLM 0.32.0 (Kimi-Linear-48B-A3B, BF16, TP2, H100):
  off -> token[1] = 3003 ; on -> token[1] = 4180 (both runs report cached_tokens=0,
  and the two candidates are a near-tie in logprob space).

Usage:
  python3 repro.py --model /path/to/Kimi-Linear-48B-A3B-Instruct \
      --tokens prompt_tokens.json --gpus GPU-<uuid1>,GPU-<uuid2>
"""
import argparse, json, os, signal, subprocess, sys, time, urllib.request

def wait_health(url, timeout, proc):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if proc.poll() is not None:
            raise RuntimeError(f"server exited early: {proc.returncode}")
        try:
            urllib.request.urlopen(url + "/health", timeout=5)
            return
        except Exception:
            time.sleep(5)
    raise TimeoutError("server not healthy in time")

def run_once(model, tokens, gpus, port, apc, mamba_dtype="bfloat16", omit_mode=False):
    cmd = ["vllm", "serve", model, "--served-model-name", "kimi",
           "--host", "127.0.0.1", "--port", str(port),
           "--dtype", "bfloat16", "--tensor-parallel-size", "2",
           "--trust-remote-code", "--max-model-len", "32768",
           "--enable-chunked-prefill", "--max-num-batched-tokens", "4096",
           "--max-num-seqs", "32",
           "--no-disable-hybrid-kv-cache-manager",
           "--mamba-cache-dtype", mamba_dtype, "--mamba-ssm-cache-dtype", "float32",
           "--kda-prefill-backend", "triton",
           "--enable-prompt-tokens-details",
           "--gpu-memory-utilization", "0.85",
           "--compilation-config", '{"cudagraph_mode": "NONE"}',
           "--enable-prefix-caching" if apc else "--no-enable-prefix-caching"]
    if not omit_mode:
        cmd += ["--mamba-cache-mode", "align"]
    import tempfile
    cache_dir = tempfile.mkdtemp(prefix=f"repro-inductor-{'on' if apc else 'off'}-")
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpus,
               TORCHINDUCTOR_CACHE_DIR=cache_dir)
    log = open(f"server-{'on' if apc else 'off'}.log", "w")
    proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env,
                            start_new_session=True)
    try:
        wait_health(f"http://127.0.0.1:{port}", 1800, proc)
        body = json.dumps({
            "model": "kimi", "prompt": tokens, "max_tokens": 32,
            "temperature": 0, "logprobs": 5,
        }).encode()
        req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/completions",
                                     data=body, headers={"Content-Type": "application/json"})
        out = json.loads(urllib.request.urlopen(req, timeout=600).read())
        c = out["choices"][0]
        toks = c["logprobs"]["tokens"]
        lp1 = c["logprobs"]["top_logprobs"][1]  # the flip point
        cached = (out.get("usage", {}).get("prompt_tokens_details") or {}).get("cached_tokens")
        return toks, lp1, cached
    finally:
        os.killpg(proc.pid, signal.SIGTERM)
        try:
            proc.wait(timeout=60)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
        log.close()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tokens", default="prompt_tokens.json")
    ap.add_argument("--gpus", required=True, help="comma-separated, e.g. GPU-uuid1,GPU-uuid2")
    ap.add_argument("--port", type=int, default=8130)
    ap.add_argument("--mamba-cache-dtype", default="bfloat16")
    ap.add_argument("--omit-mamba-cache-mode", action="store_true",
                    help="required for vLLM main where the flag was removed")
    a = ap.parse_args()
    tokens = json.load(open(a.tokens))
    off_ids, off_lp, off_cached = run_once(a.model, tokens, a.gpus, a.port, apc=False,
                                           mamba_dtype=a.mamba_cache_dtype, omit_mode=a.omit_mamba_cache_mode)
    time.sleep(10)
    on_ids, on_lp, on_cached = run_once(a.model, tokens, a.gpus, a.port, apc=True,
                                        mamba_dtype=a.mamba_cache_dtype, omit_mode=a.omit_mamba_cache_mode)
    print(f"cached_tokens: off={off_cached} on={on_cached}")
    print(f"first 4 tokens: off={off_ids[:4]} on={on_ids[:4]}")
    print(f"position-1 top logprobs:\n  off={off_lp}\n  on={on_lp}")
    n_same = sum(x == y for x, y in zip(off_ids, on_ids))
    # NOTE: /v1/completions returns decoded token strings, not ids; the
    # comparison below is positional equality of decoded token text.
    print(f"identical tokens: {n_same}/{len(off_ids)} "
          f"({'DIVERGED' if off_ids != on_ids else 'identical'})")
    print(f"full off output: {''.join(off_ids)!r}")
    print(f"full on  output: {''.join(on_ids)!r}")

if __name__ == "__main__":
    main()
