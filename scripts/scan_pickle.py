"""List every global a PyTorch .pt checkpoint would import when unpickled, and flag unexpected ones."""
import pickletools
import sys
import zipfile

SAFE_PREFIXES = ("torch", "ultralytics", "collections", "numpy", "builtins", "copy_reg", "copyreg",
                 "_codecs", "functools", "typing", "pathlib", "argparse", "types", "__builtin__")
DANGEROUS = {"os", "posix", "nt", "subprocess", "sys", "shutil", "socket", "webbrowser", "importlib",
             "runpy", "pty", "ctypes", "urllib", "http", "requests", "pickle", "marshal"}
DANGEROUS_BUILTINS = {"eval", "exec", "compile", "open", "__import__", "getattr", "setattr", "input"}


def scan(path):
    z = zipfile.ZipFile(path)
    pkls = [n for n in z.namelist() if n.endswith(".pkl")]
    found, strings = set(), []
    for n in pkls:
        for op, arg, _ in pickletools.genops(z.read(n)):
            if op.name in ("GLOBAL", "INST"):
                found.add(tuple(str(arg).split(" ", 1)) if " " in str(arg) else (str(arg), ""))
            elif op.name in ("SHORT_BINUNICODE", "BINUNICODE", "UNICODE"):
                strings.append(arg)
            elif op.name == "STACK_GLOBAL" and len(strings) >= 2:
                found.add((strings[-2], strings[-1]))
    bad = sorted((m, n) for m, n in found if m.split(".")[0] in DANGEROUS or
                 (m == "builtins" and n in DANGEROUS_BUILTINS) or not m.startswith(SAFE_PREFIXES))
    return len(found), bad


if __name__ == "__main__":
    status = 0
    for p in sys.argv[1:]:
        n, bad = scan(p)
        print(("FLAGGED " if bad else "clean   ") + p, f"({n} globals)", bad if bad else "")
        status |= bool(bad)
    sys.exit(status)
