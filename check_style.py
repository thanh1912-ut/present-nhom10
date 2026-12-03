import ast
import io
import sys
import tokenize
from pathlib import Path

max_len = 130
skip = {'.git', '__pycache__', 'notebooks', '.venv', 'venv'}


def problems(path):
    src = path.read_text()
    lines = src.splitlines()
    out = [(i, f'line longer than {max_len}') for i, line in enumerate(lines, 1) if len(line) > max_len]
    for tok in tokenize.generate_tokens(io.StringIO(src).readline):
        if tok.type == tokenize.COMMENT and not tok.string.startswith('#!'):
            out.append((tok.start[0], 'comment'))
    tree = ast.parse(src)
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)) and ast.get_docstring(node):
            out.append((getattr(node, 'lineno', 1), 'docstring'))
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            out += [(i, 'blank line inside function') for i in range(node.lineno, node.end_lineno) if not lines[i - 1].strip()]
            args = node.args.posonlyargs + node.args.args + node.args.kwonlyargs
            if node.returns is not None or any(a.annotation is not None for a in args):
                out.append((node.lineno, 'type hints'))
    for node in tree.body:
        if isinstance(node, ast.Assign):
            out += [(node.lineno, f'uppercase constant {t.id}')
                    for t in node.targets if isinstance(t, ast.Name) and t.id.isupper()]
    return sorted(out)


def main(root='.'):
    files = sorted(p for p in Path(root).rglob('*.py') if not skip & set(p.parts))
    found = [(p, i, msg) for p in files for i, msg in problems(p)]
    for p, i, msg in found:
        print(f'{p}:{i}: {msg}')
    print(f'{len(files)} files, {len(found)} problems')
    return 1 if found else 0


if __name__ == '__main__':
    sys.exit(main(*sys.argv[1:]))
