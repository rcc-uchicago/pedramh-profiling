#!/usr/bin/env python3
"""build_docs.py — assemble README.md + studies/*.md from the templates and the job's tables (login-node safe, stdlib).

    python3 build_docs.py            PASS = BUILD_DOCS_OK

Studies 1-7 and 9 come from studies_template.md (split at "## Study N"); 8 and 10 from study08_weighting.md and
study10_hidden.md. {{TABLE:<id>}} is replaced by tables/<id>.md, {{OVERVIEW_TABLE}} by tables/overview_best.md.
"""
import re
from pathlib import Path

D = Path(__file__).resolve().parent
PAGES = {1: "01_first_models", 2: "02_height_fix", 3: "03_height_fix_formula", 4: "04_which_epoch", 5: "05_learning_rate",
         6: "06_noise", 7: "07_dry_air", 8: "08_loss_weighting", 9: "09_height_fix_in_training",
         10: "10_hidden_inputs"}
OLD_TO_NEW = {1: 1, 2: 2, 3: 3, 4: 4, 5: 5, 6: 6, 7: 7, 10: 9}     # old template numbering -> new pages


def tables(s):
    return re.sub(r"\{\{TABLE:([a-z0-9_]+)\}\}", lambda m: (D / "tables" / ("%s.md" % m.group(1))).read_text().strip(), s)


def renumber_refs(s):
    """Old cross-references: study 8/9 (weighting) -> 8, study 10 -> 9, study 11 -> 10."""
    s = re.sub(r"\b(stud)(?:y|ies) 8 and 9\b", r"\1y 8", s, flags=re.I)
    s = re.sub(r"\b([Ss]tudy) 11\b", r"\1 @@11@@", s)      # placeholder so 11 -> 10 is not then caught by 10 -> 9
    s = re.sub(r"\b([Ss]tudy) 10\b", r"\1 9", s)
    return s.replace("@@11@@", "10")


def main():
    legend = ("In the table: *median change* is over all 99 fields; *better / worse / no clear change* counts fields "
              "whose 95% confidence interval excludes zero; *stable simulations* is out of 8; the last five columns "
              "are single fields, `~` = no clear change. Negative is better.")
    tpl = (D / "studies_template.md").read_text()
    parts = re.split(r"(?m)^## Study (\d+) — ", tpl)
    out = D / "studies"
    out.mkdir(exist_ok=True)
    for old in out.glob("*.md"):
        old.unlink()                     # pages are rebuilt from scratch, so renamed pages leave no stale copy
    for i in range(1, len(parts), 2):
        old = int(parts[i])
        if old not in OLD_TO_NEW:
            continue
        new = OLD_TO_NEW[old]
        body = parts[i + 1]
        title, rest = body.split("\n", 1)
        rest = rest.replace("](figures/", "](../figures/")
        rest = renumber_refs(rest)
        page = "# Study %d — %s\n\n[Back to the overview](../README.md)\n\n%s\n%s" % (new, title.strip(), legend,
                                                                                    tables(rest))
        (out / ("%s.md" % PAGES[new])).write_text(page.rstrip() + "\n")
    for n, src in ((8, "study08_weighting.md"), (10, "study10_hidden.md")):
        s = (D / src).read_text()
        s = s.replace("## Results\n", "## Results\n\n" + legend + "\n", 1)
        (out / ("%s.md" % PAGES[n])).write_text(tables(s).rstrip() + "\n")
    cat = (D / "tables" / "catalogue.md").read_text().split("\n", 2)[2].strip()
    (out / "code_names.md").write_text("# Code names\n\n[Back to the overview](../README.md)\n\nRun directories and "
                                       "older notes use short code names. Each maps to a full name and its settings."
                                       "\n\n" + cat + "\n")
    readme = (D / "README_template.md").read_text().replace(
        "{{OVERVIEW_TABLE}}", (D / "tables" / "overview_best.md").read_text().strip())
    assert "{{" not in readme
    (D / "README.md").write_text(readme)
    for p in [D / "README.md"] + sorted(out.glob("*.md")):
        t = p.read_text()
        assert "{{" not in t, p
        for f in re.findall(r"\]\(([^)#]+\.(?:png|md))\)", t):
            if f.startswith("../../"):
                continue
            if not (p.parent / f).resolve().exists():
                print("MISSING LINK", p.name, f)
    print("BUILD_DOCS_OK readme_words=%d pages=%d" % (len(readme.split()), len(list(out.glob("*.md")))))


if __name__ == "__main__":
    main()
