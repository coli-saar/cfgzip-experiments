"""Smoke test: single-schema cfgzip pipeline for the json-mode-eval dataset.

Builds the displacement for ONE dataset schema, loads it as an XgrammarProcessor,
and replays the matching saved completion to verify every token is accepted
(the same `assert accept(t)` parsing-correctness check estimate_latency.py uses).

This is the unit test that has to pass before json is wired into estimate_latency.py.

Usage:
    python test_json_pipeline.py --model qwen --idx 0
"""

import os
import pathlib

import time
import json
import argparse
import torch
from datasets import load_dataset
from transformers import AutoTokenizer

from grammars import json_schema
from cfgzip import preprocess, XgrammarProcessor


MODEL_CONFIGS = {
    "gpt":   {"model_id": "openai/gpt-oss-20b",            "ignore_range": (199998, 200018), "n_logits": 201088, "eos": 200002, "safe": "openai_gpt-oss-20b"},
    "llama": {"model_id": "meta-llama/Llama-3.2-3B-Instruct",
              "ignore_range": (128000, 128255), "n_logits": None,   "eos": 128001, "safe": "meta-llama_Llama-3.2-3B-Instruct"},
    "qwen":  {"model_id": "Qwen/Qwen3-4B-Instruct-2507",   "ignore_range": (151643, 151668), "n_logits": 151936, "eos": 151643, "safe": "Qwen_Qwen3-4B-Instruct-2507"},
}


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="qwen", choices=list(MODEL_CONFIGS))
    p.add_argument("--idx", type=int, default=0, help="dataset index to test (must not be 39 or 58)")
    p.add_argument("--results-dir", default="/home/mj/Downloads/cfg_dlm/AR/results/json",
                   help="dir holding the saved generation JSONs")
    p.add_argument("--work-dir", default="/tmp/cfgzip_latency_run/json_test",
                   help="temp dir to write the displacement to")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--num-workers", type=int, default=16)
    return p.parse_args()


def main():
    args = parse_args()
    if args.idx in (39, 58):
        raise SystemExit("idx 39 and 58 are skipped (malformed schemas)")
    cfg = MODEL_CONFIGS[args.model]
    work = pathlib.Path(args.work_dir) / f"{args.model}_schema_{args.idx}"
    work.mkdir(parents=True, exist_ok=True)

    # 1) tokenizer (gated tokenizers: HF_TOKEN env var)
    hf_token = os.environ.get("HF_TOKEN")
    tok_kwargs = {"token": hf_token} if hf_token else {}
    tokenizer = AutoTokenizer.from_pretrained(cfg["model_id"], **tok_kwargs)
    tokenizer.clean_up_tokenization_spaces = False

    # 2) schema from dataset
    print(f"[1/5] loading schema {args.idx} from NousResearch/json-mode-eval")
    ds = load_dataset("NousResearch/json-mode-eval", trust_remote_code=True)["train"]
    schema = ds[args.idx]["schema"]
    grammar_spec = json_schema.json_schema_to_grammar_spec(schema)
    print(f"      schema title: {grammar_spec.name}")
    print(f"      preproc grammar length: {len(grammar_spec.preprocessing_str)}, xgrammar length: {len(grammar_spec.xgrammar_str)}")

    # 3) cfgzip preprocess → save displacement
    print(f"[2/5] preprocessing equivalence classes (model={args.model})")
    # \x00-byte tokens get their own singleton class via skip_compute_tokens: xgrammar's runtime
    # rejects any token whose bytes contain \x00 as a special control token, but cfgzip's grammar
    # (via [^/] etc.) accepts \x00 as a valid byte. Without this, the null-byte token would join
    # a larger equivalence class and — being the shortest — become its representative, which
    # xgrammar then refuses to consume at runtime, rejecting every member of that class.
    ignore_set = set(range(*cfg["ignore_range"]))
    preprocess_kwargs = {
        "ignore_tokens": lambda _, tid: tid in ignore_set,
        "skip_compute_tokens": lambda b, _: 0 in b,
        "num_workers": args.num_workers,
    }
    if cfg["n_logits"] is not None:
        preprocess_kwargs["n_logits"] = cfg["n_logits"]
    t0 = time.perf_counter()
    eq_data = preprocess(grammar_spec.xgrammar_str, tokenizer, use_tqdm=True, **preprocess_kwargs)
    eq_data.save(str(work))
    print(f"      preprocess: {time.perf_counter() - t0:.1f}s; saved to {work}")

    # 4) build XgrammarProcessor (cpu) and locate the saved instance
    print(f"[3/5] loading processor")
    device = torch.device("cpu")
    proc = XgrammarProcessor.auto_pipeline(
        str(work), tokenizer, grammar_spec.xgrammar_str,
        batch_size=1, device=device, stop_token_ids=[cfg["eos"]],
    )
    mt = proc.mask_translator
    print(f"      n_classes={mt.n_tokens}")

    print(f"[4/5] locating instance idx={args.idx} in saved results")
    res_path = pathlib.Path(args.results_dir) / (
        f"task=json_model={cfg['safe']}_cons=displacement_mnt=500_temp=0.2_seed={args.seed}.json"
    )
    with open(res_path) as f:
        instances = json.load(f)
    matches = [x for x in instances if x.get("idx") == args.idx]
    if not matches:
        raise SystemExit(f"no instance with idx={args.idx} in {res_path}")
    inst = matches[0]
    extracted = inst["extracted_json"]
    if extracted == "```PREFIX PARSE FAILED!```":
        raise SystemExit("instance is a PREFIX PARSE FAILED — pick another idx")
    if extracted.startswith("```json"):
        extracted = extracted[7:].lstrip()

    token_ids = tokenizer(extracted, add_special_tokens=False)["input_ids"]
    if token_ids and token_ids[-1] == tokenizer.eos_token_id:
        token_ids = token_ids[:-1]
    print(f"      instance has {len(token_ids)} tokens")

    # 5) replay tokens with mask+accept; this is the parsing-correctness check (D7)
    print(f"[5/5] replaying tokens (mask+accept loop)")
    dtype = mt.logit_dtype
    n = mt.n_tokens
    total = 0.0
    for i, t in enumerate(token_ids):
        logits = torch.rand((1, n), device=mt.device, dtype=dtype)
        t0 = time.perf_counter()
        proc.update_class_mask_inplace()
        mt.mask_logits_inplace(logits)
        ok = proc.accept_tokens(torch.tensor([[t]], device=mt.device))
        total += time.perf_counter() - t0
        if not ok:
            raise SystemExit(f"reject at position {i}, token_id={t}")
    proc.matchers[0].reset()

    print()
    print(f"OK — all {len(token_ids)} tokens accepted")
    print(f"     total mask+accept time: {total:.3f}s ({total / max(len(token_ids), 1) * 1000:.2f}ms/token)")


if __name__ == "__main__":
    main()
