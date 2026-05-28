
import os
import re
import time
import signal
import tempfile
import resource
import subprocess
from tqdm import tqdm
from datasets import load_dataset
from typing import Any, Callable, Dict, List, Optional
from bython_parsing import parse as bython_to_python, reverse_parse as python_to_bython


SYSTEM_PROMPT_CPP = (
    "You are an expert programmer. Your task is to provide a code solution within a single Markdown code block "
    "for the given C++ programming problem. Do not include any direct execution commands, test cases, or usage "
    "examples within the code block."
)

SYSTEM_PROMPT_BYTHON = (
    "You are an expert programmer. Your task is to provide a code solution within a single Markdown code block "
    "for the given programming problem. Write your solution in Bython: a variant of Python that uses curly braces "
    "instead of colons and indentation to delimit blocks. For example, write `def foo(x) { return x; }` instead "
    "of `def foo(x):\\n    return x`. Do not include any direct execution commands, test cases, or usage "
    "examples within the code block."
)


def extract_question_and_declaration(row, task_name: str) -> tuple[str, str]:
    if task_name == 'cpp':
        question = row['prompt']
        start = question.find("/*") + 2
        end = question.find("*/", start)
        question = question[start:end].strip()
        declaration = row['declaration']
    else:
        question = row['prompt']
        start_idx = question.find('"""')

        if start_idx == -1:
            question = question.strip()
        else:
            end_idx = question.find('"""', start_idx + 3)
            question = (question if end_idx == -1 else question[start_idx + 3:end_idx]).strip()

        if (declaration := row['declaration'].rstrip())[-1] == '"':  # idx=142 does this for some reason...
            declaration = declaration.rstrip('"').rstrip()

        declaration = python_to_bython(declaration + '\n    pass\n').rstrip()[:-1].rstrip()[:-5].rstrip()

    return question, declaration


def extract_first_code_block(completion: str) -> str:
    """
    Best-effort extraction of the first fenced code block from a model completion.
    If no fenced block exists, return the stripped completion.
    """
    if completion is None:
        return ""
    text = completion.strip()
    if not text:
        return ""
    m = re.search(r"```[ \t]*([a-zA-Z0-9_+-]*)\n(.*?)```", text, flags=re.DOTALL)
    if m:
        code = m.group(2).strip()
        return code or text
    return text


def limit_virtual_memory():
    resource.setrlimit(resource.RLIMIT_AS, (800 * 1024 * 1024, resource.RLIM_INFINITY))


def cpp_compile_and_run(
    cpp_program: str,
    timeout_s: int = 40,
) -> tuple[bool, bool, str]:
    """
    Compile and run a C++ program in a temporary directory.

    Returns:
      (compile_success, run_success, output)
    where run_success means the compiled binary exited with code 0.
    """
    compile_timeout_s = max(1, int(timeout_s * 0.45))
    run_timeout_s = max(1, timeout_s - compile_timeout_s)

    with tempfile.TemporaryDirectory(prefix="autocodebench_cpp_eval_") as tmpdir:
        src_path = os.path.join(tmpdir, "Program.cpp")
        exe_path = os.path.join(tmpdir, "Program.exe")

        with open(src_path, "w", encoding="utf-8") as f:
            f.write(cpp_program)

        compile_cmd = ["g++", "-std=c++17", src_path, "-o", exe_path]
        # compile_cmd = ["g++", "-std=c++17", '-fsyntax-only', src_path, "-o", exe_path]

        compile_proc: Optional[subprocess.Popen[bytes]] = None
        run_proc: Optional[subprocess.Popen[bytes]] = None

        try:
            compile_proc = subprocess.Popen(
                compile_cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                preexec_fn=os.setsid,  # new process group for killpg
            )
            try:
                _, compile_stderr = compile_proc.communicate(timeout=compile_timeout_s)
            except subprocess.TimeoutExpired:
                os.killpg(compile_proc.pid, signal.SIGKILL)
                return False, False, "Timeout during compilation"

            if compile_proc.returncode != 0:
                err = (compile_stderr or b"").decode("utf-8", errors="replace").strip()
                return False, False, err or "Compilation failed"

            run_proc = subprocess.Popen(
                [exe_path],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                cwd=tmpdir,
                preexec_fn=limit_virtual_memory
            )
            try:
                run_stdout, run_stderr = run_proc.communicate(timeout=run_timeout_s)
            except subprocess.TimeoutExpired:
                os.killpg(run_proc.pid, signal.SIGKILL)
                return True, False, "Timeout during execution"

            run_success = run_proc.returncode == 0
            out_text = (run_stdout or b"").decode("utf-8", errors="replace")
            err_text = (run_stderr or b"").decode("utf-8", errors="replace")
            output = out_text
            if err_text.strip():
                output = (output + ("\n" if output else "") + err_text).strip()
            return True, run_success, output
        except Exception as e:
            return False, False, f"Error: {str(e)}"
        finally:
            for proc in (run_proc, compile_proc):
                if proc is not None and proc.poll() is None:
                    try:
                        os.killpg(proc.pid, signal.SIGKILL)
                    except Exception:
                        try:
                            proc.kill()
                        except Exception:
                            pass


def python_run(
    python_program: str,
    timeout_s: int = 40,
) -> tuple[bool, bool, str]:
    """
    Syntax-check and run a Python program in a subprocess.

    Returns:
      (compile_ok, run_ok, output)
    where compile_ok=False means a SyntaxError was detected before execution,
    and run_ok means the process exited with code 0.
    """
    # Step 1: syntax check before spawning a subprocess
    try:
        compile(python_program, '<string>', 'exec')
    except Exception as e:
        return False, False, f"{type(e).__name__}: {e}"

    run_proc: Optional[subprocess.Popen] = None

    try:
        with tempfile.TemporaryDirectory(prefix="humaneval_bython_eval_") as tmpdir:
            src_path = os.path.join(tmpdir, "solution.py")

            with open(src_path, "w", encoding="utf-8") as f:
                f.write(python_program)

            run_proc = subprocess.Popen(
                ["python", src_path],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                cwd=tmpdir,
                preexec_fn=limit_virtual_memory,
            )
            try:
                run_stdout, run_stderr = run_proc.communicate(timeout=timeout_s)
            except subprocess.TimeoutExpired:
                os.killpg(run_proc.pid, signal.SIGKILL)
                return True, False, "Timeout during execution"

            run_success = run_proc.returncode == 0
            out_text = (run_stdout or b"").decode("utf-8", errors="replace")
            err_text = (run_stderr or b"").decode("utf-8", errors="replace")
            output = out_text
            if err_text.strip():
                output = (output + ("\n" if output else "") + err_text).strip()
            return True, run_success, output
    except Exception as e:
        return False, False, f"Error: {str(e)}"
    finally:
        if run_proc is not None and run_proc.poll() is None:
            try:
                os.killpg(run_proc.pid, signal.SIGKILL)
            except Exception:
                try:
                    run_proc.kill()
                except Exception:
                    pass


def evaluate(
    generate_fn: Callable[[str, str, str], str],
    model_name_for_logging: str,
    task: str,
    sample_idxs: Optional[List[int]] = None,
    execution_timeout_s: int = 40,
    eval_code: bool = True,
    token: Optional[str] = None
) -> List[Dict[str, Any]]:
    if task == 'cpp':
        ds = load_dataset("THUDM/humaneval-x", "cpp", trust_remote_code=True, token=token)['test']
        system_prompt = SYSTEM_PROMPT_CPP
    elif task == 'bython':
        ds = load_dataset("THUDM/humaneval-x", "python", trust_remote_code=True, token=token)['test']
        system_prompt = SYSTEM_PROMPT_BYTHON
    else:
        raise ValueError(f"Unknown task: {task!r}")

    ds_iter = range(len(ds)) if sample_idxs is None else sample_idxs
    results = []

    for idx in tqdm(ds_iter):
        row = ds[idx]

        question, declaration = extract_question_and_declaration(row, task)

        t0 = time.perf_counter()
        completion = generate_fn(system_prompt, question, declaration)
        t1 = time.perf_counter()
        t_generate_s = t1 - t0
        generate_fn.reset()

        extracted_code = extract_first_code_block(completion)
        extraction_ok = bool((extracted_code or "").strip())

        full_passed = False if eval_code else None
        compile_ok = False if eval_code else None

        if extraction_ok and eval_code:
            if task == 'cpp':
                full_program = (extracted_code + "\n\n" + row["test"]).lstrip()
                compile_ok, full_run_ok, _ = cpp_compile_and_run(
                    cpp_program=full_program,
                    timeout_s=execution_timeout_s,
                )
                full_passed = compile_ok and full_run_ok
            else:
                try:
                    python_code = bython_to_python(extracted_code)
                except Exception:
                    compile_ok = False
                    full_passed = False
                else:
                    full_program = (python_code + "\n\n" + row['test']).lstrip()
                    compile_ok, full_run_ok, _ = python_run(
                        python_program=full_program,
                        timeout_s=execution_timeout_s,
                    )
                    full_passed = compile_ok and full_run_ok

        # print('----------------------------------------------------------------------------')
        # print(question)
        # print(extracted_code)
        # print(f'COMPILE={compile_ok}')
        # print(f'PASS={full_passed}')
        # print('----------------------------------------------------------------------------')

        results.append({
            "idx": idx,
            "model": model_name_for_logging,
            "question": question,
            "model_completion": completion,
            "extracted_code": extracted_code,
            "time": t_generate_s,
            "passed": full_passed,
            "compiled": compile_ok
        })

    return results
