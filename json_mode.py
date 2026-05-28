"""JSON-mode benchmark on NousResearch/json-mode-eval.

Per-instance dynamic schema: each row of the dataset has its own JSON schema,
so the displacement path builds a fresh :class:`XgrammarProcessor` per instance
from a precomputed ``<displacement_dir>/schema_<idx>`` directory (matching
``preprocess_grammars.py`` --task json output layout).

Three generators:
  * ``unconstrained`` — no grammar constraint.
  * ``displacement``  — cfgzip class-vocab matcher.
  * ``xgrammar``      — raw XGrammar2 LP over the full token vocab.

Ported from CFGDLM_v4/json_mode.py: cfgzip API; CLI paths; ``HF_TOKEN`` env var;
auto device.

Example:
    HF_TOKEN=hf_... python json_mode.py --model qwen -c displacement \\
        -m 500 -t 0.2 -s 0 -e --displacement-dir /path/to/compiled_grammars \\
        --save-dir /path/to/results
"""

import os

import json
import torch
import random
import argparse
from transformers import AutoModelForCausalLM, AutoTokenizer, LogitsProcessorList

from json_mode_utils import evaluate
from xgr_baseline_lp import XgrammarBaselineLP
from cfgzip import XgrammarProcessor


FENCE = "json"
MODELS = {
    "llama": ("meta-llama/Llama-3.2-3B-Instruct", None),
    "qwen": ("Qwen/Qwen3-4B-Instruct-2507", 151936),
    "gpt": ("openai/gpt-oss-20b", 201088),
}


def resolve_device(device):
    if device is not None:
        return torch.device(device)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def create_prompt(tokenizer, system_prompt, question):
    return tokenizer.apply_chat_template([
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": question},
        {"role": "assistant", "content": f"```{FENCE}\n"},
    ], return_tensors="pt", continue_final_message=True)["input_ids"]


def generate_constrained(model, tokenizer, logit_processor, system_prompt, question, device, generation_kwargs):
    input_ids = create_prompt(tokenizer, system_prompt, question).to(device)
    input_size = input_ids.size(-1)
    output_tokens = model.generate(
        input_ids=input_ids, logits_processor=LogitsProcessorList([logit_processor]), **generation_kwargs,
    )
    output_str = tokenizer.decode(output_tokens.flatten()[input_size:], skip_special_tokens=True)
    return f"```{FENCE}\n{output_str}```"


class UnconstrainedGenerator:
    def __init__(self, model, tokenizer, device, generation_kwargs):
        self.model, self.tokenizer = model, tokenizer
        self.device, self.generation_kwargs = device, generation_kwargs

    @torch.inference_mode()
    def __call__(self, system_prompt, question, schema, _):
        input_ids = create_prompt(self.tokenizer, system_prompt, question).to(self.device)
        input_size = input_ids.size(-1)
        output_tokens = self.model.generate(input_ids=input_ids, **self.generation_kwargs)
        output_str = self.tokenizer.decode(output_tokens.flatten()[input_size:], skip_special_tokens=True)
        return f"```{FENCE}\n{output_str}```"


class DisplacementGenerator:
    def __init__(self, model, tokenizer, displacement_dir, device, generation_kwargs):
        self.model, self.tokenizer = model, tokenizer
        self.device, self.generation_kwargs = device, generation_kwargs
        self.displacement_dir = displacement_dir

    @torch.inference_mode()
    def __call__(self, system_prompt, question, schema, idx):
        # Per-instance: each dataset row has its own schema, preprocessed to <dir>/schema_<idx>
        grammar_str = schema if isinstance(schema, str) else json.dumps(schema)
        # XgrammarProcessor.auto_pipeline expects a grammar string; for json-mode we compile via
        # the json-schema-specific path on xgrammar (mirroring the original module).
        import xgrammar as xgr
        from cfgzip import EquivalenceClassData, MaskTranslator

        inst_dir = f"{self.displacement_dir}/schema_{idx}"
        eq_data = EquivalenceClassData.load(inst_dir, device=self.device)
        mask_translator = MaskTranslator(eq_data, batch_size=1, device=self.device)

        stop_token_ids = sorted({eq_data.token_classes[self.tokenizer.eos_token_id].item()})
        tokenizer_info = xgr.TokenizerInfo(eq_data.class_representatives, stop_token_ids=stop_token_ids)
        compiler = xgr.GrammarCompiler(tokenizer_info, max_threads=8)
        compiled_grammar = compiler.compile_json_schema(grammar_str)

        proc = XgrammarProcessor.from_compiled(mask_translator, compiled_grammar, self.tokenizer, batch_size=1)
        return generate_constrained(
            self.model, self.tokenizer, proc, system_prompt, question, self.device, self.generation_kwargs,
        )


class XgrammarGenerator:
    def __init__(self, model, tokenizer, tokenizer_info, compiler, device, generation_kwargs):
        self.model, self.tokenizer = model, tokenizer
        self.device, self.generation_kwargs = device, generation_kwargs
        self.tokenizer_info, self.compiler = tokenizer_info, compiler

    @torch.inference_mode()
    def __call__(self, system_prompt, question, schema, _):
        import xgrammar as xgr
        grammar_str = schema if isinstance(schema, str) else json.dumps(schema)
        compiled_grammar = self.compiler.compile_json_schema(grammar_str)
        matcher = xgr.GrammarMatcher(compiled_grammar)
        batch_matcher = xgr.BatchGrammarMatcher(max_threads=8)
        lp = XgrammarBaselineLP(
            self.tokenizer.eos_token_id, self.tokenizer_info.vocab_size, batch_matcher, [matcher],
        )
        return generate_constrained(
            self.model, self.tokenizer, lp, system_prompt, question, self.device, self.generation_kwargs,
        )


def build_xgrammar_baseline(tokenizer, vocab_size):
    import xgrammar as xgr
    vocab_size = vocab_size or len(tokenizer.get_vocab())
    tokens = [""] * vocab_size
    for tok_id in tokenizer.get_vocab().values():
        tokens[tok_id] = tokenizer.decode(tok_id)
    tokenizer_info = xgr.TokenizerInfo(tokens, stop_token_ids=tokenizer.eos_token_id)
    compiler = xgr.GrammarCompiler(tokenizer_info, max_threads=8)
    return tokenizer_info, compiler


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True, choices=list(MODELS))
    p.add_argument("-c", "--constraint-type", required=True, choices=["unconstrained", "displacement", "xgrammar"])
    p.add_argument("-m", "--max-new-tokens", type=int, default=250)
    p.add_argument("-t", "--temperature", type=float, default=0.75)
    p.add_argument("-s", "--seed", type=int, default=0)
    p.add_argument("-e", "--eval", action="store_true", help="parse generated JSON and check equality with reference")
    p.add_argument("--displacement-dir", default=None,
                   help="dir with precomputed <model>_json/schema_<idx> subdirs; required for -c displacement")
    p.add_argument("--save-dir", default=None, help="dir to write the result JSON (skip save if omitted)")
    p.add_argument("--device", default=None, help="torch device (default: cuda if available else cpu)")
    return p.parse_args(argv)


def main(args):
    device = resolve_device(args.device)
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
        f"task=json_model={tokenizer_name.replace('/', '_')}"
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
        generate_fn = UnconstrainedGenerator(model, tokenizer, device, generation_kwargs)
    elif args.constraint_type == "displacement":
        if args.displacement_dir is None:
            raise SystemExit("--displacement-dir is required for -c displacement")
        displacement_dir = f"{args.displacement_dir.rstrip('/')}/{args.model}_json"
        generate_fn = DisplacementGenerator(model, tokenizer, displacement_dir, device, generation_kwargs)
    else:  # xgrammar
        tokenizer_info, compiler = build_xgrammar_baseline(tokenizer, vocab_size)
        generate_fn = XgrammarGenerator(model, tokenizer, tokenizer_info, compiler, device, generation_kwargs)

    results = evaluate(
        generate_fn=generate_fn,
        model_name_for_logging=save_name,
        eval_json=args.eval,
        token=hf_token,
    )

    if args.save_dir is not None:
        with open(f"{save_dir}/{save_name}", "w") as f:
            json.dump(results, f)


if __name__ == "__main__":
    main(parse_args())
