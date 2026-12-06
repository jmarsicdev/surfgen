"""Rebuild the body of proposal.tex from an XML export of the proposal document.

Usage: python doc_to_tex.py doc.xml proposal.tex
The preamble (up to \\maketitle) and the bibliography of the existing .tex file are kept;
everything between them is regenerated from the document.
"""
import re
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

KEYS = ["iso25178", "hu1992", "wu2000", "perezrafols2019", "eastwood2022", "paruchuri2024", "ho2020", "rombach2022",
        "ho2022cfg", "perez2018film", "ye2023ipadapter", "zhang2023controlnet", "chi2023", "chung2023dps", "bansal2023",
        "hu2022lora", "ke2024marigold", "sd35micro", "duereth2023", "oquab2024", "schell2024", "blondel2020"]
FIGS = {"bf785329": ("fig3_parameter_match.png", "\\textwidth"), "2b70056c": ("fig1_baseline_surfaces.png", "0.88\\textwidth"),
        "7ca7258e": ("fig2_architecture.png", "0.92\\textwidth")}
COLS = {6: "@{}lcccc>{\\raggedright\\arraybackslash}p{3.2cm}@{}", 4: "@{}p{2.1cm}p{3.3cm}p{3.0cm}L@{}", 3: "@{}p{3.3cm}Lp{1.3cm}@{}"}
MATH = [("x̂₀", "$\\hat{x}_0$"), ("x_t", "$x_t$"), ("c_text", "$c_{\\text{text}}$"), ("c_img", "$c_{\\text{img}}$"),
        ("p*", "$p^{*}$"), ("|z|", "$|z|$"), ("z²", "$z^2$"), ("z³", "$z^3$"), ("z⁴", "$z^4$"), ("mm²", "mm$^2$"),
        ("×", "$\\times$"), ("≈", "$\\approx$"), ("−", "$-$"), ("µ", "\\textmu{}"), ("μ", "\\textmu{}"), ("–", "--"),
        ("·", "$\\cdot$"), ("“", "``"), ("”", "''"), ("’", "'"), ("⁠", "")]


def esc(s):
    s = s.replace("\\", "\\textbackslash{}")
    for a, b in MATH:
        s = s.replace(a, "\x00%d\x00" % MATH.index((a, b)))
    for ch in "%&#_$":
        s = s.replace(ch, "\\" + ch)
    s = re.sub(r'"([^"]*)"', r"``\1''", s)
    s = re.sub("\x00(\\d+)\x00", lambda m: MATH[int(m.group(1))][1], s)
    s = re.sub(r"\[(\d+(?:,\s*\d+)*)\]", lambda m: "\\cite{" + ",".join(KEYS[int(n) - 1] for n in re.split(r",\s*", m.group(1))) + "}", s)
    s = re.sub(r"(\d) \\textmu\{\}m", r"\1\\,\\textmu{}m", s)
    return s


def inline(node):
    out = []
    for t in node:
        if t.tag != "text":
            continue
        if len(t):
            for c in t:
                body = esc("".join(c.itertext()))
                out.append({"bold": "\\textbf{%s}", "italic": "\\emph{%s}", "code": "\\texttt{%s}"}.get(c.tag, "%s") % body)
        else:
            out.append(esc(t.text or ""))
    s = "".join(out)
    return re.sub(r"\}\\textbf\{", "", s).replace("}\\emph{", "").strip()


def plain(node):
    return "".join(node.itertext()).strip()


def table(node, caption):
    rows = [[inline(c.find("paragraph")) for c in r.findall("cell")] for r in node.findall("row")]
    n = len(rows[0])
    env = "tabularx}{\\textwidth" if "L" in COLS[n] else "tabular"
    lines = ["\\begin{table}[!htb]", "\\caption{%s}" % caption, "\\small", "\\begin{%s}{%s}" % (env, COLS[n]), "\\toprule",
             " & ".join(rows[0]) + " \\\\", "\\midrule"]
    lines += [" & ".join(r) + " \\\\" for r in rows[1:]]
    lines += ["\\bottomrule", "\\end{%s}" % env.split("}")[0], "\\end{table}"]
    return "\n".join(lines)


def body(xml):
    root = ET.fromstring(xml)
    out, kids, i = [], list(root), 0
    while i < len(kids):
        k = kids[i]
        i += 1
        if k.tag == "paragraph":
            h = k.get("heading")
            if k.find("date") is not None or h == "1":
                continue
            txt = plain(k)
            if h == "2":
                if txt == "References":
                    break
                out.append("\\section{%s}" % esc(re.sub(r"^\d+\.\s*", "", txt)))
            elif h == "3":
                out.append("\\subsection{%s}" % esc(re.sub(r"^\d+\.\d+\s*", "", txt)))
            elif k.find("media") is not None:
                f, w = FIGS[k.find("media").get("blob").split("/")[1].split("-")[0]]
                cap = re.sub(r"^\\textbf\{Figure \d+\.\s*(.*?)\}", r"\1", inline(kids[i])).strip()
                i += 1
                out.append("\\begin{figure}[!htb]\n\\centering\n\\includegraphics[width=%s]{%s}\n\\caption{%s}\n\\end{figure}" % (w, f, cap))
            elif re.match(r"Table \d+\.", txt) and i < len(kids) and kids[i].tag == "table":
                cap = re.sub(r"^\\textbf\{Table \d+\.\s*(.*?)\}$", r"\1", inline(k))
                out.append(table(kids[i], cap))
                i += 1
            else:
                out.append(inline(k))
        elif k.tag == "list":
            env = "enumerate" if k.get("kind") == "ordered" else "itemize"
            items = ["\\item " + " ".join(inline(p) for p in li.findall("paragraph")) for li in k.findall("listItem")]
            out.append("\\begin{%s}\n%s\n\\end{%s}" % (env, "\n".join(items), env))
        elif k.tag == "codeBlock":
            out.append("\\begin{equation}\n%s\n\\end{equation}" % plain(k))
        elif k.tag == "table":
            out.append(table(k, ""))
    return "\n\n".join(out), plain(root.find("paragraph"))


def main():
    xml, tex_path = Path(sys.argv[1]).read_text(), Path(sys.argv[2])
    tex = tex_path.read_text()
    text, title = body(xml)
    head = tex[: tex.index("\\maketitle") + len("\\maketitle")]
    head = re.sub(r"(\\title\{\\vspace\{-1.5cm\}\\Large\\bfseries ).*?(\\vspace\{-0.3cm\}\})",
                  lambda m: m.group(1) + esc(title).replace("ISO 25178-2", "ISO~25178-2") + m.group(2), head, flags=re.S)
    i = tex.index("\\begin{thebibliography}")
    tail = tex[tex.rfind("\n", 0, tex.rfind("\n", 0, i)) + 1:]
    tex_path.write_text(head + "\n\n" + text + "\n\n" + tail)
    bad = sorted(set(re.findall(r"[^\x00-\x7f]", text)))
    print("title:", title)
    print("non-ASCII left in body:", bad)
    print("braces:", text.count("{") - text.count("}"), "| begin/end:", text.count("\\begin{") - text.count("\\end{"),
          "| figures:", text.count("\\begin{figure}"), "tables:", text.count("\\begin{table}"), "equations:", text.count("\\begin{equation}"),
          "| words:", len(re.sub(r"\\[a-zA-Z]+|[{}$]", " ", text).split()))


main()
