"""Latency benchmark: cfgzip (token-class compression) vs. raw XGrammar2.

Replays saved generation outputs and times constrained-decoding overhead per
token, for two paths:

  * ``disp`` — cfgzip: an :class:`XgrammarProcessor` whose matcher operates over
    the compressed equivalence-class vocabulary (loaded from a precomputed
    displacement dir via :class:`EquivalenceClassData`).
  * ``xgr``  — baseline: a raw XGrammar2 matcher over the full token vocabulary.

The ``assert accept(t)`` inside the timing loop doubles as a parsing-correctness
check (ROADMAP D7): every token in the saved completion must be accepted by the
matcher operating over the compressed class vocab.

Ported from CFGDLM_v4/latency/estimate_latency.py: inline ``disp_*`` masking
replaced with cfgzip's ``EquivalenceClassData.load`` + ``XgrammarProcessor``;
paths are CLI args; the hardcoded HF token is gone — gated tokenizers (Llama)
read it from the ``HF_TOKEN`` environment variable.

Example:
    python estimate_latency.py --task xml --models llama qwen \\
        --data-dir /path/to/results --displacement-dir /path/to/compiled_grammars
"""

import time
import json
import signal
import argparse
import torch
import xgrammar as xgr
from tqdm import tqdm
from datasets import load_dataset
from transformers import AutoTokenizer

from grammars import cpp, bython, xml, json_schema
from cfgzip import EquivalenceClassData, XgrammarProcessor


# model -> (tokenizer id, eos token id, vocab size override or None)
# vocab override: some models reserve logit slots beyond len(tokenizer.get_vocab()).
MODELS = {
    "llama": ("meta-llama/Llama-3.2-3B-Instruct", 128001, None),
    "qwen": ("Qwen/Qwen3-4B-Instruct-2507", 151643, 151936),
    "gpt": ("openai/gpt-oss-20b", 200002, 201088),
}
GRAMMARS = {"cpp": cpp, "xml": xml, "bython": bython}
# json has no static grammar module: each instance has its own schema, compiled on the fly.
TASKS = list(GRAMMARS) + ["json"]
JSON_SKIP_IDX = {39, 58}  # malformed schemas in NousResearch/json-mode-eval


def _timeout_handler(*_):
    raise TimeoutError()


def resolve_device(device):
    if device is not None:
        return torch.device(device)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def build_disp_path(displacement_dir, tokenizer, grammar_str, eos_id, device):
    """cfgzip path: mask/accept closures over an XgrammarProcessor (class vocab).

    Returns ``(mask_fn, accept_fn, reset_fn, n_tokens, device, dtype)``.
    """
    proc = XgrammarProcessor.auto_pipeline(
        displacement_dir, tokenizer, grammar_str,
        batch_size=1, device=device, stop_token_ids=[eos_id],
    )
    mt = proc.mask_translator

    def mask_fn(logits):  # logits: (1, n_tokens)
        proc.update_class_mask_inplace()
        mt.mask_logits_inplace(logits)

    def accept_fn(token_id):
        return proc.accept_tokens(torch.tensor([[token_id]], device=mt.device))

    def reset_fn():
        proc.matchers[0].reset()

    return mask_fn, accept_fn, reset_fn, mt.n_tokens, mt.device, mt.logit_dtype


def build_xgr_path(tokenizer, grammar_str, eos_id, vocab_size, device):
    """Baseline path: raw XGrammar2 matcher over the full token vocabulary.

    Returns ``(mask_fn, accept_fn, reset_fn, n_tokens, device, dtype)``.
    """
    vocab_size = vocab_size or len(tokenizer.get_vocab())
    tokens = [""] * vocab_size
    for tok_str_id in tokenizer.get_vocab().values():
        tokens[tok_str_id] = tokenizer.decode(tok_str_id)

    tokenizer_info = xgr.TokenizerInfo(tokens, stop_token_ids=eos_id)
    compiled = xgr.GrammarCompiler(tokenizer_info, max_threads=8).compile_grammar(grammar_str)
    matcher = xgr.GrammarMatcher(compiled)
    bitmask = xgr.allocate_token_bitmask(1, tokenizer_info.vocab_size)
    dtype = torch.float32 if device.type == "cpu" else torch.bfloat16

    def mask_fn(logits):  # logits: (1, vocab_size)
        matcher.fill_next_token_bitmask(bitmask)
        xgr.apply_token_bitmask_inplace(logits, bitmask.to(logits.device))

    def accept_fn(token_id):
        return matcher.accept_token(token_id)

    return mask_fn, accept_fn, matcher.reset, vocab_size, device, dtype


def time_instance(token_ids, n_tokens, device, dtype, mask_fn, accept_fn, timeout):
    """Time mask+accept over a token sequence. Returns seconds (float) or 'timeout'.

    Only mask+accept is timed (logit allocation is excluded). ``assert accept_fn``
    is the parsing-correctness check: a saved token the grammar rejects fails loudly.
    """
    signal.signal(signal.SIGALRM, _timeout_handler)
    signal.setitimer(signal.ITIMER_REAL, timeout)
    latency = 0.0
    try:
        for t in token_ids:
            logits = torch.rand((1, n_tokens), device=device, dtype=dtype)
            t0 = time.perf_counter()
            mask_fn(logits)
            assert accept_fn(t)
            latency += time.perf_counter() - t0
    except TimeoutError:
        latency = "timeout"
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
    return latency


def fp_prefix(data_dir, task, tokenizer_name):
    safe = tokenizer_name.replace("/", "_")
    return f"{data_dir}/task={task}_model={safe}"


def run(args):
    device = resolve_device(args.device)
    is_json = args.task == "json"
    static_grammar_str = None if is_json else GRAMMARS[args.task].xgrammar_str
    fence = "by" if args.task == "bython" else args.task
    extracted = args.task if args.task in ("xml", "json") else "code"
    config_str = f"mnt={args.mnt}_temp={args.temp}"

    # json: per-instance schema lookup; load the dataset once and cache spec by idx.
    json_dataset = load_dataset("NousResearch/json-mode-eval", trust_remote_code=True)["train"] if is_json else None
    json_spec_cache: dict[int, str] = {}

    def json_grammar_for(idx: int) -> str:
        if idx not in json_spec_cache:
            json_spec_cache[idx] = json_schema.json_schema_to_grammar_spec(
                json_dataset[idx]["schema"]
            ).xgrammar_str
        return json_spec_cache[idx]

    for model in args.models:
        tokenizer_name, eos_id, vocab_size = MODELS[model]
        # token read from HF_TOKEN env var (gated models); no hardcoded token (P6/D11).
        tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
        tokenizer.clean_up_tokenization_spaces = False
        fp_pfx = fp_prefix(args.data_dir, args.task, tokenizer_name)
        displacement_dir = f"{args.displacement_dir}/{model}_{args.task}"

        for path in args.paths:
            # Static-grammar tasks build the matcher once; json defers per-instance.
            if not is_json:
                if path == "disp":
                    mask_fn, accept_fn, reset_fn, n_tokens, dev, dtype = build_disp_path(
                        displacement_dir, tokenizer, static_grammar_str, eos_id, device,
                    )
                else:
                    mask_fn, accept_fn, reset_fn, n_tokens, dev, dtype = build_xgr_path(
                        tokenizer, static_grammar_str, eos_id, vocab_size, device,
                    )

            latency_key = f"latency_{path}"
            for seed in args.seeds:
                print(f"model={model}; path={path}; seed={seed}")
                file_fp = f"{fp_pfx}_cons=displacement_{config_str}_seed={seed}.json"
                with open(file_fp, "r") as f:
                    instances = json.load(f)

                for inst in tqdm(instances):
                    extracted_code = inst[f"extracted_{extracted}"]
                    if extracted_code == "```PREFIX PARSE FAILED!```":
                        inst[latency_key] = "failed"
                        continue
                    if extracted_code.startswith(f"```{fence}"):
                        extracted_code = extracted_code[(3 + len(fence)):].lstrip()

                    if is_json:
                        idx = inst["idx"]
                        if idx in JSON_SKIP_IDX:
                            inst[latency_key] = "failed"
                            continue
                        grammar_str = json_grammar_for(idx)
                        inst_disp = f"{displacement_dir}/schema_{idx}"
                        if path == "disp":
                            mask_fn, accept_fn, reset_fn, n_tokens, dev, dtype = build_disp_path(
                                inst_disp, tokenizer, grammar_str, eos_id, device,
                            )
                        else:
                            mask_fn, accept_fn, reset_fn, n_tokens, dev, dtype = build_xgr_path(
                                tokenizer, grammar_str, eos_id, vocab_size, device,
                            )

                    token_ids = tokenizer(extracted_code, add_special_tokens=False)["input_ids"]
                    if token_ids and token_ids[-1] == tokenizer.eos_token_id:
                        token_ids = token_ids[:-1]

                    inst[latency_key] = time_instance(
                        token_ids, n_tokens, dev, dtype, mask_fn, accept_fn, args.timeout,
                    )
                    reset_fn()

                done = [x[latency_key] for x in instances if not isinstance(x[latency_key], str)]
                print(f"  total seconds: {sum(done)}")
                with open(file_fp, "w") as f:
                    json.dump(instances, f)

    if not args.no_report:
        report(args)


def report(args):
    """Aggregate per-seed latencies into a per-model summary (total/example/token/timeout)."""
    extracted = args.task if args.task in ("xml", "json") else "code"
    config_str = f"mnt={args.mnt}_temp={args.temp}"

    for model in args.models:
        tokenizer_name, _, _ = MODELS[model]
        tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
        fp_pfx = fp_prefix(args.data_dir, args.task, tokenizer_name)

        print(f"\n\nMODEL={model}:")
        for path in args.paths:
            key = f"latency_{path}"
            totals, per_ex, per_tok, timeouts = [], [], [], []

            for seed in args.seeds:
                file_fp = f"{fp_pfx}_cons=displacement_{config_str}_seed={seed}.json"
                with open(file_fp, "r") as f:
                    instances = json.load(f)

                total, n_ex, n_tok, n_timeout = 0.0, 0, 0, 0
                for inst in instances:
                    n_inst_tok = len(tokenizer(inst[f"extracted_{extracted}"], add_special_tokens=False)["input_ids"])
                    if isinstance(inst[key], str):
                        n_timeout += inst[key] == "timeout"
                    else:
                        total += inst[key]
                        n_tok += n_inst_tok
                        n_ex += 1

                totals.append(total)
                per_ex.append(total / n_ex if n_ex else float("nan"))
                per_tok.append(total / n_tok if n_tok else float("nan"))
                timeouts.append(n_timeout)

            n = len(args.seeds)
            print(f"    {path.upper()}:")
            print(f"        TOTAL:       {sum(totals) / n}")
            print(f"        PER EXAMPLE: {sum(per_ex) / n}")
            print(f"        PER TOKEN:   {sum(per_tok) / n}")
            print(f"        TIMED OUT:   {sum(timeouts) / n}")


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--task", required=True, choices=TASKS)
    p.add_argument("--models", nargs="+", default=list(MODELS), choices=list(MODELS))
    # TEMP (CPU runs): the "xgr" baseline runs the full-vocab matcher per step (~orders slower; hours on
    # CPU) — disabled here. Restore by re-adding "xgr" to default/choices; build_xgr_path() is kept for that.
    p.add_argument("--paths", nargs="+", default=["disp"], choices=["disp"],
                   help="disp = cfgzip class-vocab (xgr full-vocab baseline temporarily disabled for CPU)")
    p.add_argument("--data-dir", required=True, help="dir with saved generation output JSONs")
    p.add_argument("--displacement-dir", required=True,
                   help="dir with precomputed displacement subdirs (<model>_<task>/)")
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    p.add_argument("--mnt", type=int, default=500)
    p.add_argument("--temp", type=float, default=0.2)
    p.add_argument("--timeout", type=float, default=900.0)
    p.add_argument("--device", default=None, help="torch device (default: cuda if available else cpu)")
    p.add_argument("--no-report", action="store_true", help="skip the aggregate summary pass")
    return p.parse_args(argv)


if __name__ == "__main__":
    run(parse_args())
