"""注释前后"代码等价性"校验。

两套指纹:
  strict = ast.dump(ast.parse(src))        # 任何 docstring 变化也会变 (注释不影响)
  code   = tokenize 剥掉注释与 docstring 后的源码指纹  # 只反映真正的代码

用法:
  python _ast_hash.py save            -> 写 runs/_ast_before.json (两套都存)
  python _ast_hash.py check [文件...] -> 与基线比对, 不一致非 0 退出
"""
import glob
import hashlib
import io
import json
import os
import sys
import tokenize

BASE = "runs/_ast_before.json"


def code_fingerprint(src: str) -> str:
    """把注释和 docstring 全部剔除后重新拼出源码, 再取哈希。"""
    out = []
    prev_type = tokenize.NEWLINE
    for tok in tokenize.generate_tokens(io.StringIO(src).readline):
        ttype, text = tok.type, tok.string
        if ttype in (tokenize.COMMENT, tokenize.NL, tokenize.ENCODING):
            continue
        if ttype == tokenize.STRING:
            # docstring: 出现在 NEWLINE/INDENT/DEDENT 之后的第一条字符串
            if prev_type in (tokenize.NEWLINE, tokenize.INDENT, tokenize.DEDENT, tokenize.NL):
                continue
        if ttype == tokenize.ENDMARKER:
            continue
        out.append(text)
        prev_type = ttype
    return hashlib.sha256(" ".join(out).encode()).hexdigest()[:16]


def strict_fingerprint(src: str) -> str:
    import ast

    try:
        return hashlib.sha256(ast.dump(ast.parse(src)).encode()).hexdigest()[:16]
    except SyntaxError as exc:
        return f"SYNTAX_ERROR: {exc}"


def scan():
    cur = {}
    for path in sorted(glob.glob("*.py")):
        if path.startswith("_ast_hash"):
            continue
        with open(path, encoding="utf-8") as f:
            src = f.read()
        cur[path] = {"strict": strict_fingerprint(src), "code": code_fingerprint(src)}
    return cur


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "check"
    cur = scan()
    if mode == "save":
        os.makedirs("runs", exist_ok=True)
        with open(BASE, "w", encoding="utf-8") as f:
            json.dump(cur, f, ensure_ascii=False, indent=1)
        print(f"已记录 {len(cur)} 个文件 (strict + code 两套指纹)")
        return
    with open(BASE, encoding="utf-8") as f:
        before = json.load(f)
    only = set(sys.argv[2:])
    code_bad, strict_bad, missing = [], [], []
    for path, fp in cur.items():
        if path not in before or (only and path not in only):
            continue
        if before[path]["code"] != fp["code"]:
            code_bad.append(path)
        elif before[path]["strict"] != fp["strict"]:
            strict_bad.append(path)
    for path in before:
        if path not in cur:
            missing.append(path)
    print(f"比对 {len(cur) if not only else len(only)} 个文件: 代码被改动 {len(code_bad)}, "
          f"仅文档变化 {len(strict_bad)}, 缺失 {len(missing)}")
    if code_bad:
        print("代码被改动:", code_bad)
    if only:
        pass
    elif strict_bad:
        print("仅文档变化(允许):", strict_bad)
    if missing:
        print("缺失:", missing)
    sys.exit(0 if not code_bad and not missing else 1)


if __name__ == "__main__":
    main()
