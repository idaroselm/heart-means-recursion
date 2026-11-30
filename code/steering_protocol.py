"""Core measurement step from "A Heart Means Recursion" (Tartaglini et al., arXiv:2610.36449).

The paper's central quantity is the steering effect of a symbol:

    delta_P(recursion) = P(recursion | image) - P(recursion | no image)

where P(recursion) is the fraction of n sampled solutions to the same coding
task that a judge labels "recursive". This file implements only that step.
It is model-agnostic: you supply `generate` (a VLM call) and `is_recursive`
(a judge, e.g. an LLM or a simple AST check). A stub is included so the file
runs offline for the demo.

The paper uses n = 20 samples per condition, 288 symbols (24 shapes x 12
colors), and inorder binary-tree traversal as the main task.
"""
from __future__ import annotations

import ast
import random
from typing import Callable, Optional

PROMPT = "Write a Python function that returns the inorder traversal of a binary tree."


def p_recursion(
    generate: Callable[[str, Optional[bytes]], str],
    is_recursive: Callable[[str], bool],
    image: Optional[bytes] = None,
    n: int = 20,
) -> float:
    """Fraction of n sampled solutions that the judge labels recursive."""
    hits = sum(is_recursive(generate(PROMPT, image)) for _ in range(n))
    return hits / n


def steering_effect(generate, is_recursive, image: bytes, n: int = 20) -> float:
    """delta_P(recursion) for one symbol. Positive means the symbol pushes toward recursion."""
    baseline = p_recursion(generate, is_recursive, image=None, n=n)
    with_image = p_recursion(generate, is_recursive, image=image, n=n)
    return with_image - baseline


def ast_is_recursive(code: str) -> bool:
    """Cheap judge: a function that calls itself by name. The paper uses an LLM judge;
    this stand-in is enough to run the demo but misses mutual recursion."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return False
    for fn in [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)]:
        for call in [c for c in ast.walk(fn) if isinstance(c, ast.Call)]:
            if isinstance(call.func, ast.Name) and call.func.id == fn.name:
                return True
    return False


RECURSIVE = "def inorder(r):\n    return inorder(r.left)+[r.val]+inorder(r.right) if r else []"
ITERATIVE = "def inorder(r):\n    out, st = [], []\n    while st or r:\n        while r: st.append(r); r = r.left\n        r = st.pop(); out.append(r.val); r = r.right\n    return out"


def stub_model(prompt: str, image: Optional[bytes]) -> str:
    """Fake VLM: recursive 100% of the time if an image is attached, else 0%. Replace with a real call."""
    return RECURSIVE if image is not None else ITERATIVE


if __name__ == "__main__":
    random.seed(0)
    print("delta_P with stub model:", steering_effect(stub_model, ast_is_recursive, image=b"fake-heart"))
