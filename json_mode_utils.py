
import json
import re
import time
from typing import Any, Callable, Dict, List, Optional
from datasets import load_dataset
from tqdm import tqdm


def extract_first_json(completion: str) -> str:
    """
    Best-effort extraction of JSON from a model completion.
    First tries to extract from a fenced code block; if none exists, returns the stripped completion.
    """
    if completion is None:
        return ""
    text = completion.strip()
    if not text:
        return ""

    m = re.search(r"```[ \t]*(?:[a-zA-Z0-9_+-]*)?\n(.*?)```", text, flags=re.DOTALL)
    if m:
        inner = m.group(1).strip()
        return inner or text
    return text


def json_equal(a: Any, b: Any) -> bool:
    """Recursive exact key/value equivalence check for parsed JSON values."""
    if type(a) is not type(b):
        return False
    if isinstance(a, dict):
        if set(a.keys()) != set(b.keys()):
            return False
        return all(json_equal(a[k], b[k]) for k in a)
    if isinstance(a, list):
        if len(a) != len(b):
            return False
        return all(json_equal(x, y) for x, y in zip(a, b))
    return a == b


def evaluate(
    generate_fn: Callable[[str, str, str, int], str],
    model_name_for_logging: str,
    sample_idxs: Optional[List[int]] = None,
    eval_json: bool = True,
    token: Optional[str] = None
) -> List[Dict[str, Any]]:
    ds = load_dataset("NousResearch/json-mode-eval", trust_remote_code=True, token=token)['train']
    ds_iter = range(len(ds)) if sample_idxs is None else sample_idxs
    results = []

    for idx in tqdm(ds_iter):
        if idx == 39 or idx == 58: continue  # something weird with 39...

        row = ds[idx]
        system_prompt = row['prompt'][0]['content']
        question = row['prompt'][1]['content']
        schema = row['schema']

        t0 = time.perf_counter()
        completion = generate_fn(system_prompt, question, schema, idx)
        t1 = time.perf_counter()
        t_generate_s = t1 - t0

        extracted_json = extract_first_json(completion)
        extraction_ok = bool((extracted_json or "").strip())

        parse_ok = False if eval_json else None
        passed = False if eval_json else None

        if extraction_ok and eval_json:
            try:
                parsed_output = json.loads(extracted_json)
                parse_ok = True
                reference = json.loads(row['completion'])
                passed = json_equal(parsed_output, reference)
            except (json.JSONDecodeError, ValueError):
                parse_ok = False
                passed = False

        results.append({
            "idx": idx,
            "model": model_name_for_logging,
            "question": question,
            "model_completion": completion,
            "extracted_json": extracted_json,
            "time": t_generate_s,
            "passed": passed,
            "parse_ok": parse_ok,
        })

    return results
