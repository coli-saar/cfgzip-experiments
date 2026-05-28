"""Post-hoc syntactic-correctness check on saved unconstrained generation outputs.

Replays each instance's tokens through a cfgzip class-vocab matcher and, on
rejection, flips ``parse_ok``/``passed``/``compiled``/``keyword_score`` to False.
Reads + writes the saved generation JSONs in place — meant to be run against a
copy of the archives, not the originals.

This is what produces the paper's "Syn." (syntactic-correctness) column for
unconstrained rows: an unconstrained generation that parses through the grammar
is syntactically correct; one that doesn't isn't.

Ported from CFGDLM_v4/syntax_check.py: cfgzip API (XgrammarProcessor +
accept_tokens replace the inline disp_decode_step / xgr.GrammarMatcher); CLI
paths; ``HF_TOKEN`` env var; auto device.

Example:
    HF_TOKEN=hf_... python syntax_check.py --task xml --models llama qwen \\
        --data-dir /path/to/results --displacement-dir /path/to/compiled_grammars
"""

import os
import json
import torch
import argparse
from tqdm import tqdm
from transformers import AutoTokenizer

from grammars import cpp, bython, xml
from cfgzip import XgrammarProcessor


MODELS = {
    "llama": "meta-llama/Llama-3.2-3B-Instruct",
    "qwen": "Qwen/Qwen3-4B-Instruct-2507",
    "gpt": "openai/gpt-oss-20b",
}
GRAMMARS = {"cpp": cpp, "xml": xml, "bython": bython}
TASKS = list(GRAMMARS)


def resolve_device(device):
    if device is not None:
        return torch.device(device)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def run(args):
    device = resolve_device(args.device)
    grammar_module = GRAMMARS[args.task]
    fence = "by" if args.task == "bython" else args.task
    extracted = args.task if args.task == "xml" else "code"
    config_str = f"mnt={args.mnt}_temp={args.temp}"
    parse_ok_key = "parse_ok" if args.task == "xml" else "compiled"

    hf_token = os.environ.get("HF_TOKEN")
    tok_kwargs = {"token": hf_token} if hf_token else {}

    for model in args.models:
        tokenizer_name = MODELS[model]
        tokenizer = AutoTokenizer.from_pretrained(tokenizer_name, **tok_kwargs)
        tokenizer.clean_up_tokenization_spaces = False

        displacement_dir = f"{args.displacement_dir.rstrip('/')}/{model}_{args.task}"
        # Compile once per (model, task) — the grammar is static; per-instance we just rebuild a
        # fresh processor from the compiled grammar so its matcher/state start clean.
        mask_translator, compiled_grammar = XgrammarProcessor.load_and_compile(
            displacement_dir, tokenizer, grammar_module.xgrammar_str,
            batch_size=1, device=device, stop_token_ids=[tokenizer.eos_token_id],
        )

        fp_pfx = f"{args.data_dir.rstrip('/')}/task={args.task}_model={tokenizer_name.replace('/', '_')}"

        for seed in args.seeds:
            print(f"model={model}; seed={seed}")
            file_fp = f"{fp_pfx}_cons=unconstrained_{config_str}_seed={seed}.json"
            with open(file_fp, "r") as f:
                instances = json.load(f)

            for inst in tqdm(instances):
                if not inst.get(parse_ok_key):
                    continue
                extracted_code = inst[f"extracted_{extracted}"]
                if extracted_code.startswith(f"```{fence}"):
                    extracted_code = extracted_code[(3 + len(fence)):].lstrip()

                proc = XgrammarProcessor.from_compiled(
                    mask_translator, compiled_grammar, tokenizer, batch_size=1,
                )

                inst_tokens = tokenizer(extracted_code, add_special_tokens=False)["input_ids"]
                if inst_tokens and inst_tokens[-1] == tokenizer.eos_token_id:
                    inst_tokens = inst_tokens[:-1]

                rejected = False
                for t in inst_tokens:
                    if not proc.accept_tokens(torch.tensor([[t]], device=mask_translator.device)):
                        rejected = True
                        break

                if rejected:
                    if args.task == "xml":
                        inst["parse_ok"] = False
                        inst["passed"] = False
                        inst["keyword_score"] = 0.0
                    else:
                        inst["passed"] = False
                        inst["compiled"] = False

            with open(file_fp, "w") as f:
                json.dump(instances, f)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--task", required=True, choices=TASKS)
    p.add_argument("--models", nargs="+", default=list(MODELS), choices=list(MODELS))
    p.add_argument("--data-dir", required=True, help="dir with saved unconstrained generation JSONs")
    p.add_argument("--displacement-dir", required=True,
                   help="dir with precomputed displacement subdirs (<model>_<task>/)")
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    p.add_argument("--mnt", type=int, default=500)
    p.add_argument("--temp", type=float, default=0.2)
    p.add_argument("--device", default=None, help="torch device (default: cuda if available else cpu)")
    return p.parse_args(argv)


if __name__ == "__main__":
    run(parse_args())
