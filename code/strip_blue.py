r"""strip_blue.py -- remove the blue revision markup (\rev{...}, {\color{blue}% ... }) from a LaTeX file."""
import sys, re

def strip(s):
    s = re.sub(r"%% v15: text revised.*\n", "", s)
    s = s.replace("\\newcommand{\\rev}[1]{\\textcolor{blue}{#1}}\n", "")
    s = s.replace("\\section[Conclusions]{\\rev{Conclusions}}", "\\section{Conclusions}")
    out, i = [], 0
    while True:
        j = s.find("\\rev{", i)
        k = s.find("{\\color{blue}%\n", i)
        if j < 0 and k < 0:
            out.append(s[i:]); break
        if k < 0 or (0 <= j < k):
            start, open_at, skip = j, j + 4, 5
        else:
            start, open_at, skip = k, k, len("{\\color{blue}%\n")
        out.append(s[i:start])
        depth, p = 0, open_at
        while True:                       # find the matching closing brace
            c = s[p]
            if c == "\\":
                p += 2; continue
            if c == "{": depth += 1
            elif c == "}":
                depth -= 1
                if depth == 0: break
            p += 1
        inner = s[start + skip:p]
        out.append(strip(inner) if ("\\rev{" in inner or "{\\color{blue}" in inner) else inner)
        i = p + 1
    return "".join(out)

src, dst = sys.argv[1], sys.argv[2]
t = strip(open(src).read())
bad = [m.start() for m in re.finditer(r"\\rev\{|color\{blue\}|\\textcolor", t)]
assert not bad, [t[max(0,b-80):b+40] for b in bad]
open(dst, "w").write(t)
