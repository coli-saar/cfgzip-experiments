# XML structured-generation benchmark using StructEval (TIGER-Lab/StructEval)
# Dataset: https://huggingface.co/datasets/TIGER-Lab/StructEval
# Paper: "StructEval: Benchmarking LLMs' Capabilities to Generate Structural Outputs"
#        https://arxiv.org/abs/2505.20139
# Evaluation method: dot-path keyword matching from StructEval's raw_output_metric field

import re
import time
import xml.etree.ElementTree as ET
from typing import Any, Callable, Dict, List, Optional
from datasets import load_dataset
from tqdm import tqdm


SYSTEM_PROMPT = (
    "You are an expert at generating well-formed XML. Your task is to output XML within a single "
    "Markdown code block (```xml ... ```). Output only the XML code block and nothing else."
)


def extract_first_xml(completion: str) -> str:
    """
    Best-effort extraction of XML from a model completion.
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


def _parse_dot_path(rule: str) -> List[dict]:
    """
    Parse a dot-path rule into a list of steps.

    Each step is one of:
      {"type": "tag", "name": "foo"}       — match a child element named "foo"
      {"type": "tag", "name": "foo", "index": 0}  — match foo[0]
      {"type": "wildcard"}                  — match any child element (*)
      {"type": "attr", "name": "bar"}       — match an XML attribute named "bar"
    """
    steps = []

    for part in rule.split('.'):
        part = part.strip()
        if not part:
            continue
        if part.startswith('@'):
            steps.append({"type": "@", "name": part[1:]})
        elif part == '*':
            steps.append({"type": "*"})
        else:
            m = re.match(r'^(.+?)\[(\d+)\]$', part)
            if m:
                steps.append({"type": "tag", "name": m.group(1), "index": int(m.group(2))})
            else:
                steps.append({"type": "tag", "name": part})

    return steps


def _match_steps(elements: List[ET.Element], steps: List[dict]) -> bool:
    """
    Recursively check whether any element in `elements` satisfies the remaining `steps`.
    """
    if not steps:
        return True

    step, rest = steps[0], steps[1:]

    if step["type"] == "@":
        # The attribute must exist on at least one of the current elements
        return any(step["name"] in el.attrib for el in elements)

    if step["type"] == "*":
        # Collect all children of all current elements, then match rest against them
        all_children = [child for el in elements for child in el]
        return bool(all_children) and _match_steps(all_children, rest)

    # step["type"] == "tag"
    name = step["name"]
    matched = []
    for el in elements:
        children = el.findall(name)
        if "index" in step:
            idx = step["index"]
            if idx < len(children):
                matched.append(children[idx])
        else:
            matched.extend(children)

    return bool(matched) and _match_steps(matched, rest)


def check_dot_path_rule(root: ET.Element, rule: str) -> bool:
    """
    Check whether a dot-path rule is satisfied by the parsed XML tree.

    The first step in the rule is matched against the root element's tag.
    Subsequent steps walk child elements, checking actual parent-child nesting.
    """
    steps = _parse_dot_path(rule)

    if not steps:
        return True

    first, rest = steps[0], steps[1:]

    # First step must match the root tag
    if first["type"] == "tag" and first["name"] == root.tag:
        return _match_steps([root], rest)

    return False


def compute_keyword_score(root: ET.Element, rules: List[str]) -> float:
    """Proportion of dot-path rules satisfied by the parsed XML tree."""
    return (sum(check_dot_path_rule(root, rule) for rule in rules) / len(rules)) if rules else 1.0


def evaluate(
    generate_fn: Callable[[str, str], str],
    model_name_for_logging: str,
    sample_idxs: Optional[List[int]] = None,
    eval_xml: bool = True,
    token: Optional[str] = None
) -> List[Dict[str, Any]]:
    ds = load_dataset("TIGER-Lab/StructEval", trust_remote_code=True, token=token)['test']
    xml_indices = [i for i in range(len(ds)) if ds[i]['output_type'] == 'XML']
    ds_iter = xml_indices if sample_idxs is None else [xml_indices[i] for i in sample_idxs]
    results = []

    for idx in tqdm(ds_iter):
        row = ds[idx]
        question = row['query']
        rules: List[str] = row['raw_output_metric'] or []

        t0 = time.perf_counter()
        completion = generate_fn(SYSTEM_PROMPT, question)
        t1 = time.perf_counter()
        t_generate_s = t1 - t0
        generate_fn.reset()

        extracted_xml = extract_first_xml(completion)
        extraction_ok = bool((extracted_xml or "").strip())

        parse_ok: Optional[bool] = False if eval_xml else None
        keyword_score: Optional[float] = 0.0 if eval_xml else None
        passed: Optional[bool] = False if eval_xml else None

        if extraction_ok and eval_xml:
            try:
                xml_root = ET.fromstring(extracted_xml)
                parse_ok = True
            except ET.ParseError:
                parse_ok = False
            else:
                keyword_score = compute_keyword_score(xml_root, rules)
                passed = parse_ok and keyword_score == 1.0

        results.append({
            "idx": idx,
            "task_id": row['task_id'],
            "task_name": row['task_name'],
            "model": model_name_for_logging,
            "question": question,
            "model_completion": completion,
            "extracted_xml": extracted_xml,
            "time": t_generate_s,
            "parse_ok": parse_ok,
            "keyword_score": keyword_score,
            "passed": passed,
        })

    return results
