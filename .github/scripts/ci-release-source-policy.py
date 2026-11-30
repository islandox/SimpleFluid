#!/usr/bin/env python3
"""Check whether a Release baseline differs only by ordinary arithmetic edits."""

import argparse
import base64
import json
from pathlib import Path
import re
import subprocess
import sys

from tree_sitter import Language, Parser
import tree_sitter_cpp


GIT_OBJECT = re.compile(r"(?:[0-9a-f]{40}|[0-9a-f]{64})\Z")
NUMBER = re.compile(rb"(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?[fFlLuU]*")
ARITHMETIC = {b"+", b"-", b"*", b"/", b"%"}
BLOCKS = {"compound_statement", "if_statement", "else_clause", "for_statement", "for_range_loop",
          "while_statement", "do_statement", "switch_statement", "case_statement"}


def named_children(node):
    return [child for child in node.named_children if not child.is_extra]


def arithmetic_spans(node, source: bytes):
    """Mask literals and arithmetic operators while retaining operands and structure."""
    if node is None:
        return []
    if node.type == "number_literal":
        token = source[node.start_byte:node.end_byte]
        return [(node.start_byte, node.end_byte, b"number")] if NUMBER.fullmatch(token) else []
    if node.type == "parenthesized_expression":
        children = named_children(node)
        return arithmetic_spans(children[0], source) if len(children) == 1 else []
    if node.type in {"binary_expression", "unary_expression"}:
        operation = node.child_by_field_name("operator")
        spans = []
        if operation is not None and source[operation.start_byte:operation.end_byte] in ARITHMETIC:
            spans.append((operation.start_byte, operation.end_byte, b"operator"))
        fields = ("left", "right") if node.type == "binary_expression" else ("argument",)
        for field in fields:
            spans.extend(arithmetic_spans(node.child_by_field_name(field), source))
        return spans
    # Keep other operands in the fingerprint, including every token in a
    # call, macro invocation, template argument, or type expression.
    return []


def body_spans(node, source: bytes):
    if node.type in BLOCKS:
        for child in named_children(node):
            yield from body_spans(child, source)
        return
    expression = None
    children = named_children(node)
    if node.type == "return_statement" and len(children) == 1:
        expression = children[0]
    elif node.type == "expression_statement" and len(children) == 1 and children[0].type == "assignment_expression":
        expression = children[0].child_by_field_name("right")
    elif node.type == "declaration":
        kind = node.child_by_field_name("type")
        declaration = node.child_by_field_name("declarator")
        if kind is not None and kind.type == "primitive_type" and declaration is not None:
            if declaration.type == "init_declarator" and len(children) == 2:
                name = declaration.child_by_field_name("declarator")
                if name is not None and name.type == "identifier":
                    expression = declaration.child_by_field_name("value")
    if expression is not None:
        yield from arithmetic_spans(expression, source)


def function_spans(scope, source: bytes):
    for node in scope.named_children:
        if node.type == "namespace_definition":
            body = node.child_by_field_name("body")
            if body is not None:
                yield from function_spans(body, source)
        if node.type != "function_definition" or node.has_error:
            continue
        body = node.child_by_field_name("body")
        if body is None or body.type != "compound_statement":
            continue
        header = source[node.start_byte:body.start_byte]
        return_type = node.child_by_field_name("type")
        # An unqualified type name can be a macro expanding to a deduced return type.
        if ((return_type is not None and return_type.type == "type_identifier")
                or re.search(rb"\b(?:auto|decltype|constexpr|consteval)\b", header)):
            continue
        yield from body_spans(body, source)


def masked_source(parser: Parser, source: bytes) -> bytes:
    if b"\0" in source:
        raise ValueError("The source is not a text translation unit")
    root = parser.parse(source).root_node
    spans = sorted(function_spans(root, source))
    previous = 0
    result = []
    for start, end, kind in spans:
        result.extend((source[previous:start], b"\0" + kind + b"\0"))
        previous = end
    result.append(source[previous:])
    return b"".join(result)


def git(repo: Path, *args: str) -> bytes:
    return subprocess.check_output(["git", "-C", str(repo), *args], stderr=subprocess.PIPE, timeout=60)


def check(repo: Path, manifest: dict, fetch: bool = False) -> None:
    commit = manifest["source"]["commit"]
    tree = manifest["source"]["tree"]
    if not GIT_OBJECT.fullmatch(commit) or not GIT_OBJECT.fullmatch(tree):
        raise ValueError("The cached source identity is invalid")
    tree_tag = base64.urlsafe_b64encode(bytes.fromhex(tree)[:6]).decode("ascii")
    if not manifest["identity"].endswith("-" + tree_tag):
        raise ValueError("The cached source identity is invalid")
    revision = f"{commit}^{{commit}}^{{tree}}"
    try:
        actual_tree = git(repo, "rev-parse", "--verify", revision).decode().strip()
    except subprocess.CalledProcessError:
        if not fetch:
            raise
        git(repo, "fetch", "--no-tags", "--depth=1", "origin", commit)
        actual_tree = git(repo, "rev-parse", "--verify", revision).decode().strip()
    if actual_tree != tree:
        raise ValueError("The cached commit does not match its recorded tree")
    git(repo, "diff", "--no-ext-diff", "--quiet", "HEAD", "--")
    if git(repo, "ls-files", "--others", "--exclude-standard", "--", "src", "cmake"):
        raise ValueError("The current checkout has untracked build inputs")

    parser = Parser(Language(tree_sitter_cpp.language()))
    changes = git(repo, "diff", "--no-ext-diff", "--no-renames", "--raw", "-z", commit, "HEAD", "--")
    entries = changes.split(b"\0")[:-1]
    for metadata, raw_path in zip(entries[::2], entries[1::2], strict=True):
        old_mode, new_mode, _, _, status = metadata[1:].split()
        path = Path(raw_path.decode())
        if (status != b"M" or old_mode != new_mode or old_mode != b"100644" or path.suffix != ".cc"
                or path.parts[:2] not in {("src", "FVM"), ("src", "solvers")} or "unitTests" in path.parts):
            raise ValueError(f"Outside the Release arithmetic policy: {path}")
        old = git(repo, "show", f"{commit}:{path.as_posix()}")
        new = git(repo, "show", f"HEAD:{path.as_posix()}")
        if masked_source(parser, old) != masked_source(parser, new):
            raise ValueError(f"Edit outside supported arithmetic in {path}")
    print(f"Release source policy passed for {commit} ({len(entries) // 2} files)")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--fetch-missing", action="store_true")
    args = parser.parse_args()
    try:
        check(Path.cwd(), json.loads(args.manifest.read_text(encoding="utf-8")), args.fetch_missing)
    except (OSError, subprocess.SubprocessError, ValueError, KeyError, TypeError) as error:
        print(f"Release source policy requires a fresh link for changed libraries: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
