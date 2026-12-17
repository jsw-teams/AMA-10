#!/usr/bin/env python3
"""
AMA-10 bilingual conversation and generated-code review through the production CLI.

The script prints complete responses for human review, records natural 4-gram
repetition and latency stats, and runs generated prime/Fibonacci code in a short-
lived process with a restricted Python AST and builtin allowlist.
"""
import argparse
import ast
import os
import re
import subprocess
import sys
import time

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")


def run_chat_script(engine: str, ckpt: str, turns: list[str], system: str = "", max_new: int = 1024, temp: float = 0.45, quant: int = 16, plat: int = 0, dev: int = 0, timeout_s: int = 1800, raw_output_dir: str | None = None, artifact_tag: str = "run") -> tuple[list[bytes], bool]:
    cmd = [
        engine, "--chat",
        "--platform", str(plat), "--device", str(dev),
        "--ckpt", ckpt,
        "--max-new", str(max_new),
        "--temp", str(temp),
        "--quant", str(quant),
    ]
    if system:
        cmd += ["--system", system]
    inp = "\n".join(turns + ["/stats", "/quit"]) + "\n"
    timed_out = False
    try:
        proc = subprocess.run(cmd, input=inp.encode("utf-8"), stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=timeout_s)
        raw_stdout, raw_stderr = proc.stdout, proc.stderr
        return_code = proc.returncode
    except subprocess.TimeoutExpired as exc:
        timed_out = True
        raw_stdout = exc.stdout or b""
        raw_stderr = exc.stderr or b""
        return_code = None
    if return_code not in (0, None):
        raise RuntimeError(f"AMA-10 chat exited {return_code}: {raw_stderr.decode('utf-8', errors='replace')}")
    # Keep model output as bytes so invalid UTF-8 and byte counts remain observable.
    blocks = [restore_windows_text_bytes(b) for b in re.findall(rb"\[AMA-10\] (.*?)(?:\r?\n)  \[Turn \d+ \|", raw_stdout, flags=re.DOTALL)]
    if timed_out:
        partial_start = raw_stdout.rfind(b"[AMA-10] ")
        if partial_start >= 0 and raw_stdout[partial_start:] and not re.search(rb"(?:\r?\n)  \[Turn \d+ \|", raw_stdout[partial_start:]):
            blocks.append(raw_stdout[partial_start + len(b"[AMA-10] "):])
    stats = re.findall(rb"\[Stats\].*", raw_stdout)
    if stats:
        print(f"    {stats[-1].decode('utf-8', errors='replace')}")
    turn_metrics = re.findall(rb"\[Turn (\d+) \| (\d+)B \| TTFT=([0-9.]+)ms \| ([0-9.]+) B/s.*?R4=([0-9.]+)\]", raw_stdout)
    for turn_id, byte_count, ttft_ms, byte_rate, engine_r4 in turn_metrics:
        print(f"    [ENGINE TURN {turn_id.decode()}] generated_bytes={byte_count.decode()} TTFT_ms={ttft_ms.decode()} bytes_per_second={byte_rate.decode()} R4_bytes={engine_r4.decode()}")
    if timed_out:
        print(f"    [TIMEOUT] elapsed_limit_s={timeout_s} captured_stdout_bytes={len(raw_stdout)}")
    if raw_output_dir:
        os.makedirs(raw_output_dir, exist_ok=True)
        with open(os.path.join(raw_output_dir, f"{artifact_tag}_engine_stdout.bin"), "wb") as f:
            f.write(raw_stdout)
        with open(os.path.join(raw_output_dir, f"{artifact_tag}_engine_stderr.bin"), "wb") as f:
            f.write(raw_stderr)
        for i, block in enumerate(blocks, 1):
            with open(os.path.join(raw_output_dir, f"{artifact_tag}_turn_{i:02d}.bin"), "wb") as f:
                f.write(block)
    if not timed_out and len(turn_metrics) != len(blocks):
        raise RuntimeError(
            f"{artifact_tag}: captured {len(blocks)} response blocks but engine reported "
            f"{len(turn_metrics)} completed turns"
        )
    for i, (metric, block) in enumerate(zip(turn_metrics, blocks), 1):
        engine_bytes = int(metric[1])
        engine_r4 = float(metric[4])
        local_r4 = ngram_r4(block)
        if len(block) != engine_bytes:
            raise RuntimeError(
                f"{artifact_tag} turn {i}: restored payload has {len(block)} bytes; "
                f"engine reports {engine_bytes}"
            )
        if abs(local_r4 - engine_r4) >= 0.00051:
            raise RuntimeError(
                f"{artifact_tag} turn {i}: local R4={local_r4:.6f}; "
                f"engine reports {engine_r4:.3f}"
            )
        print(f"    [CAPTURE CHECK {i}] bytes and R4 match engine counters")
    return blocks, timed_out


def ngram_r4(text: bytes | str) -> float:
    b = text if isinstance(text, bytes) else text.encode("utf-8")
    if len(b) < 8:
        return 0.0
    grams = [b[i:i+4] for i in range(len(b) - 3)]
    return 1.0 - len(set(grams)) / float(len(grams))


def is_valid_utf8(raw: bytes) -> bool:
    try:
        raw.decode("utf-8", errors="strict")
        return True
    except UnicodeDecodeError:
        return False


def restore_windows_text_bytes(raw: bytes) -> bytes:
    """Undo the C runtime's stdout LF-to-CRLF translation for model payload bytes."""
    if os.name != "nt":
        return raw
    restored = bytearray()
    i = 0
    while i < len(raw):
        if raw[i] == 13 and i + 2 < len(raw) and raw[i + 1] == 13 and raw[i + 2] == 10:
            restored.extend((13, 10))
            i += 3
        elif raw[i] == 13 and i + 1 < len(raw) and raw[i + 1] == 10:
            restored.append(10)
            i += 2
        else:
            restored.append(raw[i])
            i += 1
    return bytes(restored)


def run_generated_unit_tests(code: str, function_name: str, test_id: str) -> tuple[bool, str]:
    """Run model code in a short-lived process with a small AST and builtin allowlist."""
    harness = r'''
import ast, sys

function_name, test_id = sys.argv[1:3]
source = sys.stdin.read()
tree = ast.parse(source, mode="exec")
allowed = {
    ast.Module, ast.FunctionDef, ast.arguments, ast.arg, ast.Return, ast.If,
    ast.For, ast.Assign, ast.AugAssign, ast.Expr, ast.Pass,
    ast.Name, ast.Constant, ast.Tuple, ast.BinOp, ast.UnaryOp, ast.Compare, ast.BoolOp,
    ast.Call, ast.keyword, ast.Load, ast.Store,
    ast.Add, ast.Sub, ast.Mult, ast.FloorDiv, ast.Div, ast.Mod, ast.Pow,
    ast.UAdd, ast.USub, ast.Not, ast.And, ast.Or,
    ast.Eq, ast.NotEq, ast.Lt, ast.LtE, ast.Gt, ast.GtE,
}
for node in ast.walk(tree):
    if type(node) not in allowed:
        raise ValueError("unsupported syntax: " + type(node).__name__)
    if isinstance(node, ast.Name) and node.id.startswith("__"):
        raise ValueError("dunder names are not allowed")
    if isinstance(node, ast.Call):
        if not isinstance(node.func, ast.Name):
            raise ValueError("only direct function calls are allowed")
        if node.func.id not in {"range", "int", "len", "abs", function_name}:
            raise ValueError("call is not allowed: " + node.func.id)
    if isinstance(node, ast.FunctionDef) and (node.decorator_list or node.name.startswith("__")):
        raise ValueError("decorators and dunder functions are not allowed")

safe_builtins = {"range": range, "int": int, "len": len, "abs": abs}
ns = {"__builtins__": safe_builtins}
exec(compile(tree, "<ama10-generated>", "exec"), ns, ns)
fn = ns.get(function_name)
if not callable(fn):
    raise ValueError("required function not defined: " + function_name)
if test_id == "is_prime":
    cases = [(0, False), (1, False), (2, True), (17, True), (18, False), (97, True)]
else:
    cases = [(0, 0), (1, 1), (2, 1), (5, 5), (10, 55)]
for value, expected in cases:
    actual = fn(value)
    if actual != expected or type(actual) is not type(expected):
        raise AssertionError(f"{function_name}({value}) returned {actual!r}; expected {expected!r}")
print("PASS", len(cases), "cases")
'''
    try:
        proc = subprocess.run(
            [sys.executable, "-I", "-S", "-X", "utf8", "-c", harness, function_name, test_id],
            input=code,
            text=True,
            encoding="utf-8",
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=5,
            env={key: value for key, value in os.environ.items()
                 if key.upper() in {"SYSTEMROOT", "WINDIR", "TEMP", "TMP", "PATH"}},
        )
    except subprocess.TimeoutExpired:
        return False, "timed out after 5s"
    details = (proc.stdout + proc.stderr).strip()
    return proc.returncode == 0 and details.startswith("PASS "), details or f"exit {proc.returncode}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", default=r".\src\build\ama10_engine.exe")
    ap.add_argument("--ckpt", default=r"runs/p4_warehouse/checkpoints/candidate.ama")
    ap.add_argument("--quant", type=int, default=16)
    ap.add_argument("--platform", type=int, default=0)
    ap.add_argument("--device", type=int, default=0)
    ap.add_argument("--timeout", type=int, default=1800, help="seconds allowed for each full multi-turn device session")
    ap.add_argument("--raw-output-dir", help="write exact generated response bytes and full engine stdout for review")
    args = ap.parse_args()

    print("=" * 78)
    print(f"AMA-10 PRODUCTION ASSISTANT STRESS-TEST ({args.ckpt} | Q{args.quant})")
    print("=" * 78)

    # 1. English Long Multi-Turn Dialogue & Memory Test (6 turns)
    print("\n--- [TEST 1] English 6-Turn Long-Dialogue Context & Memory ---")
    en_turns = [
        "Hi! My name is Elena and I am designing a solar-powered ocean glider named Horizon-7 with a 42-kilogram hull.",
        "What are the three biggest engineering challenges for long-duration autonomous underwater gliders? Keep your answer structured.",
        "Great. Now compare lithium-iron-phosphate batteries against lithium-ion batteries for marine reliability.",
        "Write a concise Python function `buoyancy_force(volume_m3, density=1025.0, g=9.81)` that returns buoyant force in Newtons.",
        "Quick memory check: what is my name, what is my glider called, and how much does its hull weigh?",
        "Summarize our entire conversation above in 3 bullet points.",
    ]
    en_res, en_timeout = run_chat_script(args.engine, args.ckpt, en_turns,
                             system="You are AMA-10, a precise, helpful, well-structured AI assistant.",
                             max_new=4096, temp=0.35, quant=args.quant, plat=args.platform, dev=args.device,
                             timeout_s=args.timeout, raw_output_dir=args.raw_output_dir, artifact_tag="en")
    overall_ok = len(en_res) == len(en_turns)
    if en_timeout:
        overall_ok = False
    if not overall_ok:
        print(f"    [FAIL] Expected {len(en_turns)} English turns, received {len(en_res)}")
    for i, (q, a) in enumerate(zip(en_turns, en_res), 1):
        if not a:
            overall_ok = False
        valid_utf8 = is_valid_utf8(a)
        if not valid_utf8:
            overall_ok = False
        print(f"  [EN Turn {i}] U: {q}")
        print(f"             A (R4_bytes={ngram_r4(a):.3f}, raw={len(a)}B, UTF8={'valid' if valid_utf8 else 'invalid'}): {a.decode('utf-8', errors='replace')}\n")

    # 2. Chinese Multi-Turn Expressiveness, Reasoning & Memory Test (5 turns)
    print("\n--- [TEST 2] Chinese 5-Turn Expressiveness, Logic & Memory ---")
    zh_turns = [
        "你好！我叫林远，我正在成都研发一款叫“青鸾三号”的低功耗边缘语音设备，预算控制在 800 元以内。",
        "请用清晰易懂、有条理的中文解释：为什么在边缘端部署大模型时，量化（如 INT8/INT4）和 KV Cache 管理同样重要？",
        "如果一个设备每小时消耗 4.5 瓦功率，一块 36 瓦时的电池在考虑 85% 转换效率的情况下大约能续航多久？请写出计算步骤。",
        "请回顾一下：我叫什么名字、设备叫什么、研发城市和预算分别是多少？",
        "请给我写一段 120 字左右、自然流畅的产品发布会开场白，介绍青鸾三号的核心亮点。",
    ]
    zh_res, zh_timeout = run_chat_script(args.engine, args.ckpt, zh_turns,
                             system="你是 AMA-10，一名中文表达自然清晰、逻辑严谨、乐于助人的通用人工智能助手。",
                             max_new=4096, temp=0.35, quant=args.quant, plat=args.platform, dev=args.device,
                             timeout_s=args.timeout, raw_output_dir=args.raw_output_dir, artifact_tag="zh")
    if zh_timeout:
        overall_ok = False
    if len(zh_res) != len(zh_turns):
        overall_ok = False
        print(f"    [FAIL] Expected {len(zh_turns)} Chinese turns, received {len(zh_res)}")
    for i, (q, a) in enumerate(zip(zh_turns, zh_res), 1):
        if not a:
            overall_ok = False
        valid_utf8 = is_valid_utf8(a)
        if not valid_utf8:
            overall_ok = False
        print(f"  [ZH Turn {i}] U: {q}")
        print(f"             A (R4_bytes={ngram_r4(a):.3f}, raw={len(a)}B, UTF8={'valid' if valid_utf8 else 'invalid'}): {a.decode('utf-8', errors='replace')}\n")

    # 3. Executable Code Generation Verification
    print("\n--- [TEST 3] Executable Python Code Generation ---")
    code_turns = [
        "Write a Python function `is_prime(n)` that returns True if integer n is prime and False otherwise. Provide clean Python code inside ```python ... ```.",
        "Now write a Python function `fibonacci(n)` returning the n-th Fibonacci number (fibonacci(0)=0, fibonacci(1)=1) using an iterative loop.",
    ]
    code_res, code_timeout = run_chat_script(args.engine, args.ckpt, code_turns,
                               system="You are an expert Python programmer. Write clean, bug-free code.",
                               max_new=4096, temp=0.20, quant=args.quant, plat=args.platform, dev=args.device,
                               timeout_s=args.timeout, raw_output_dir=args.raw_output_dir, artifact_tag="code")
    if code_timeout:
        overall_ok = False
    if len(code_res) != len(code_turns):
        overall_ok = False
        print(f"    [FAIL] Expected {len(code_turns)} code turns, received {len(code_res)}")
    for i, (q, a) in enumerate(zip(code_turns, code_res), 1):
        if not a:
            overall_ok = False
            print(f"  [CODE {i}] U: {q}\n           [FAIL] empty response\n")
            continue
        print(f"  [CODE {i}] U: {q}")
        valid_utf8 = is_valid_utf8(a)
        if not valid_utf8:
            overall_ok = False
        answer = a.decode("utf-8", errors="replace")
        print(f"           A (raw={len(a)}B, UTF8={'valid' if valid_utf8 else 'invalid'}): {answer}\n")
        m = re.search(r"```(?:python)?\s*(.*?)```", answer, flags=re.DOTALL)
        code = m.group(1) if m else answer
        fn_name, test_id = ("is_prime", "is_prime") if i == 1 else ("fibonacci", "fibonacci")
        ok, details = run_generated_unit_tests(code, fn_name, test_id)
        overall_ok = overall_ok and ok
        print(f"           [ISOLATED EXEC AUDIT {test_id}]: {'PASS' if ok else 'FAIL'} ({details})")

    print(f"\n[RESPONSE COMPLETENESS + GENERATED-CODE CHECK] {'PASS' if overall_ok else 'FAIL'}")
    print("[QUALITATIVE NOTE] Fluent, correct conversation and reasoning require human review of the full responses above.")
    return 0 if overall_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
