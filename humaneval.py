"""HumanEval-X functional-correctness benchmark for cpp / bython generation.

Three generators:
  * ``unconstrained`` — no grammar constraint.
  * ``displacement``  — cfgzip: :class:`XgrammarProcessor` over the compressed
    class vocabulary (loaded from a precomputed displacement dir).
  * ``xgrammar``      — baseline: raw XGrammar2 LP over the full token vocab
    (:class:`xgr_baseline_lp.XgrammarBaselineLP`).

Ported from CFGDLM_v4/humaneval.py: imports moved to the cfgzip public API;
hardcoded ``/nethome/...`` paths replaced with CLI args; hardcoded HF token
removed (gated tokenizers read ``HF_TOKEN`` from env); ``device=0`` replaced
with auto-resolved torch device.

Example:
    HF_TOKEN=hf_... python humaneval.py --task cpp --model llama \\
        -c displacement -m 500 -t 0.2 -s 0 -e \\
        --displacement-dir /path/to/compiled_grammars \\
        --save-dir /path/to/results
"""

import os

import json
import torch
import random
import argparse
from transformers import AutoModelForCausalLM, AutoTokenizer, LogitsProcessor, LogitsProcessorList

from grammars import cpp, bython
from humaneval_utils import evaluate
from xgr_baseline_lp import XgrammarBaselineLP
from cfgzip import XgrammarProcessor


MODELS = {
    "llama": ("meta-llama/Llama-3.2-3B-Instruct", None),
    "qwen": ("Qwen/Qwen3-4B-Instruct-2507", 151936),
    "gpt": ("openai/gpt-oss-20b", 201088),
}
GRAMMARS = {"cpp": (cpp, "cpp"), "bython": (bython, "by")}


def resolve_device(device):
    if device is not None:
        return torch.device(device)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def create_prompt(tokenizer, system_prompt, question, decl, fence):
    return tokenizer.apply_chat_template([
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": question},
        {"role": "assistant", "content": f"```{fence}\n{decl}"},
    ], return_tensors="pt", continue_final_message=True)["input_ids"]


def generate_constrained(model, tokenizer, logit_processor, system_prompt, question, decl,
                         fence, device, generation_kwargs):
    if not logit_processor.accept_prefix(
        tokenizer(decl, return_tensors="pt", add_special_tokens=False)["input_ids"]
    ):
        return "```PREFIX PARSE FAILED!```"

    input_ids = create_prompt(tokenizer, system_prompt, question, decl, fence).to(device)
    input_size = input_ids.size(-1)
    output_tokens = model.generate(
        input_ids=input_ids, logits_processor=LogitsProcessorList([logit_processor]), **generation_kwargs,
    )
    return f"```{fence}\n{decl}{tokenizer.decode(output_tokens.flatten()[input_size:])}"


class UnconstrainedGenerator:
    def __init__(self, model, tokenizer, fence, device, generation_kwargs):
        self.model, self.tokenizer, self.fence = model, tokenizer, fence
        self.device, self.generation_kwargs = device, generation_kwargs

    @torch.inference_mode()
    def __call__(self, system_prompt, question, decl):
        input_ids = create_prompt(self.tokenizer, system_prompt, question, decl, self.fence).to(self.device)
        input_size = input_ids.size(-1)
        output_tokens = self.model.generate(input_ids=input_ids, **self.generation_kwargs)
        return f"```{self.fence}\n{decl}{self.tokenizer.decode(output_tokens.flatten()[input_size:])}"

    def reset(self):
        pass


class DisplacementGenerator:
    def __init__(self, model, tokenizer, mask_translator, compiled_grammar, fence, device, generation_kwargs):
        self.model, self.tokenizer, self.fence = model, tokenizer, fence
        self.device, self.generation_kwargs = device, generation_kwargs
        self.mask_translator, self.compiled_grammar = mask_translator, compiled_grammar
        self._proc = None

    @torch.inference_mode()
    def __call__(self, system_prompt, question, decl):
        # fresh per-call processor: clears _live_batches / _step_gt_0 and gives a fresh matcher
        self._proc = XgrammarProcessor.from_compiled(
            self.mask_translator, self.compiled_grammar, self.tokenizer, batch_size=1,
        )
        return generate_constrained(
            self.model, self.tokenizer, self._proc, system_prompt, question, decl,
            self.fence, self.device, self.generation_kwargs,
        )

    def reset(self):
        if self._proc is not None:
            self._proc.matchers[0].reset()


class XgrammarGenerator:
    def __init__(self, model, tokenizer, tokenizer_info, compiled_grammar, fence, device, generation_kwargs):
        import xgrammar as xgr
        self.model, self.tokenizer, self.fence = model, tokenizer, fence
        self.device, self.generation_kwargs = device, generation_kwargs
        self.tokenizer_info, self.compiled_grammar = tokenizer_info, compiled_grammar
        self._matcher = xgr.GrammarMatcher(compiled_grammar)
        self._batch_matcher = xgr.BatchGrammarMatcher(max_threads=8)

    @torch.inference_mode()
    def __call__(self, system_prompt, question, decl):
        lp = XgrammarBaselineLP(
            self.tokenizer.eos_token_id, self.tokenizer_info.vocab_size,
            self._batch_matcher, [self._matcher],
        )
        return generate_constrained(
            self.model, self.tokenizer, lp, system_prompt, question, decl,
            self.fence, self.device, self.generation_kwargs,
        )

    def reset(self):
        self._matcher.reset()


def build_xgrammar_baseline(tokenizer, grammar_str, vocab_size):
    """Compile the full-vocab xgrammar matcher for the baseline path."""
    import xgrammar as xgr
    vocab_size = vocab_size or len(tokenizer.get_vocab())
    tokens = [""] * vocab_size
    for tok_id in tokenizer.get_vocab().values():
        tokens[tok_id] = tokenizer.decode(tok_id)
    tokenizer_info = xgr.TokenizerInfo(tokens, stop_token_ids=tokenizer.eos_token_id)
    compiler = xgr.GrammarCompiler(tokenizer_info, max_threads=8)
    compiled_grammar = compiler.compile_grammar(grammar_str)
    return tokenizer_info, compiled_grammar


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--task", required=True, choices=list(GRAMMARS))
    p.add_argument("--model", required=True, choices=list(MODELS))
    p.add_argument("-c", "--constraint-type", required=True, choices=["unconstrained", "displacement", "xgrammar"])
    p.add_argument("-m", "--max-new-tokens", type=int, default=250)
    p.add_argument("-t", "--temperature", type=float, default=0.75)
    p.add_argument("-s", "--seed", type=int, default=0)
    p.add_argument("-e", "--eval", action="store_true", help="execute generated code and check pass/fail")
    p.add_argument("--displacement-dir", default=None,
                   help="dir with precomputed displacement subdirs (<model>_<task>/); required for -c displacement")
    p.add_argument("--save-dir", default=None, help="dir to write the result JSON (skip save if omitted)")
    p.add_argument("--device", default=None, help="torch device (default: cuda if available else cpu)")
    return p.parse_args(argv)


def main(args):
    device = resolve_device(args.device)
    grammar_module, fence = GRAMMARS[args.task]
    tokenizer_name, vocab_size = MODELS[args.model]

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(args.seed)

    generation_kwargs = {
        "do_sample": True, "top_k": 0, "top_p": 1.0,
        "temperature": args.temperature, "max_new_tokens": args.max_new_tokens,
    }

    save_name = (
        f"task={args.task}_model={tokenizer_name.replace('/', '_')}"
        f"_cons={args.constraint_type}_mnt={args.max_new_tokens}"
        f"_temp={args.temperature}_seed={args.seed}.json"
    )
    if args.save_dir is not None:
        save_dir = args.save_dir.rstrip("/")
        assert os.path.isdir(save_dir) and save_name not in os.listdir(save_dir)

    hf_token = os.environ.get("HF_TOKEN")
    tok_kwargs = {"token": hf_token} if hf_token else {}
    model = AutoModelForCausalLM.from_pretrained(tokenizer_name, device_map="auto", **tok_kwargs)
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name, **tok_kwargs)
    tokenizer.clean_up_tokenization_spaces = False

    if args.constraint_type == "unconstrained":
        generate_fn = UnconstrainedGenerator(model, tokenizer, fence, device, generation_kwargs)
    elif args.constraint_type == "displacement":
        if args.displacement_dir is None:
            raise SystemExit("--displacement-dir is required for -c displacement")
        displacement_dir = f"{args.displacement_dir.rstrip('/')}/{args.model}_{args.task}"
        mask_translator, compiled_grammar = XgrammarProcessor.load_and_compile(
            displacement_dir, tokenizer, grammar_module.xgrammar_str,
            batch_size=1, device=device, stop_token_ids=[tokenizer.eos_token_id],
        )
        generate_fn = DisplacementGenerator(
            model, tokenizer, mask_translator, compiled_grammar, fence, device, generation_kwargs,
        )
    else:  # xgrammar
        tokenizer_info, compiled_grammar = build_xgrammar_baseline(
            tokenizer, grammar_module.xgrammar_str, vocab_size,
        )
        generate_fn = XgrammarGenerator(
            model, tokenizer, tokenizer_info, compiled_grammar, fence, device, generation_kwargs,
        )

    results = evaluate(
        generate_fn=generate_fn,
        model_name_for_logging=save_name,
        task=args.task,
        eval_code=args.eval,
        token=hf_token,
    )

    if args.save_dir is not None:
        with open(f"{save_dir}/{save_name}", "w") as f:
            json.dump(results, f)


if __name__ == "__main__":
    main(parse_args())
