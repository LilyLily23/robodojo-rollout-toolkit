#!/usr/bin/env python3
"""Compare explicit Isaac Sim/Kit imports against extracted 5.1 and 6.2 source trees."""

import argparse
import ast
from collections import defaultdict
from functools import lru_cache
from pathlib import Path


class Extensions:
    def __init__(self, root):
        self.roots = [child for parent in root.glob('exts*') if parent.is_dir()
                      for child in sorted(parent.iterdir()) if child.is_dir()]

    @lru_cache(maxsize=None)
    def modules(self, module):
        relative = Path(*module.split('.'))
        sources = set()
        namespace = False
        for root in self.roots:
            candidate = root / relative
            for possible in (candidate.with_suffix('.py'), candidate.with_suffix('.pyi'), candidate / '__init__.py'):
                if possible.is_file():
                    sources.add(possible)
            if candidate.is_dir():
                namespace = True
            elif any(candidate.parent.glob(candidate.name + '.*.so')):
                namespace = True
        return tuple(sorted(sources)), namespace

    @lru_cache(maxsize=None)
    def status(self, module, name):
        child, namespace = self.modules(f'{module}.{name}')
        if child or namespace:
            return 'submodule'
        sources, namespace = self.modules(module)
        if not sources:
            return 'namespace_or_native' if namespace else 'module_absent'
        unresolved = False
        for source in sources:
            package = module if source.name == '__init__.py' else module.rpartition('.')[0]
            try:
                nodes = ast.parse(source.read_text(encoding='utf-8')).body
            except (SyntaxError, UnicodeError):
                unresolved = True
                continue
            for node in nodes:
                if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == name:
                    return 'defined'
                if isinstance(node, (ast.Assign, ast.AnnAssign)):
                    targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                    if any(isinstance(target, ast.Name) and target.id == name for target in targets):
                        return 'assigned'
                if isinstance(node, ast.Import):
                    if any((alias.asname or alias.name.split('.')[0]) == name for alias in node.names):
                        return 'imported'
                if isinstance(node, ast.ImportFrom):
                    if any((alias.asname or alias.name) == name for alias in node.names):
                        return 'imported'
                    if any(alias.name == '*' for alias in node.names):
                        relative = '.'.join(package.split('.')[:len(package.split('.')) - node.level + 1]) if node.level else ''
                        from_module = '.'.join(filter(None, (relative, node.module)))
                        if from_module == module or not from_module:
                            unresolved = True
                            continue
                        status = self.status(from_module, name)
                        if status in {'defined', 'assigned', 'submodule', 'imported', 'reexported'}:
                            return 'reexported'
                        unresolved = unresolved or status in {'namespace_or_native', 'dynamic'}
                if isinstance(node, ast.FunctionDef) and node.name == '__getattr__':
                    unresolved = True
                if isinstance(node, ast.If):
                    unresolved = unresolved or any(isinstance(inner, (ast.ImportFrom, ast.Import)) and
                        any((alias.asname or alias.name) in {name, '*'} for alias in inner.names) for inner in ast.walk(node))
        return 'dynamic' if unresolved else 'export_absent'


def references(source):
    result = defaultdict(set)
    for directory in source:
        for path in directory.rglob('*.py'):
            try:
                tree = ast.parse(path.read_text(encoding='utf-8'))
            except (SyntaxError, UnicodeError):
                continue
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom) and node.level == 0 and node.module and node.module.startswith(('isaacsim', 'omni.')):
                    for name in node.names:
                        if name.name != '*':
                            result[(node.module, name.name)].add(f'{directory.name}/{path.relative_to(directory)}:{node.lineno}')
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('legacy', type=Path)
    parser.add_argument('modern', type=Path)
    parser.add_argument('sources', type=Path, nargs='+')
    args = parser.parse_args()
    old, new = map(Extensions, (args.legacy, args.modern))
    refs = references(args.sources)
    print(f'{len(refs)} unique explicit symbol imports across {sum(map(len, refs.values()))} source sites')
    for (module, name), paths in sorted(refs.items()):
        before = old.status(module, name)
        after = new.status(module, name)
        if before != after and after in {'module_absent', 'export_absent', 'dynamic', 'namespace_or_native'}:
            print(f'{before} -> {after}\t{module}.{name}\t' + ', '.join(sorted(paths)))


if __name__ == '__main__':
    main()
