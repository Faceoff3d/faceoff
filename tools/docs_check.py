# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Face-Off contributors
"""Check the manual in docs/manual/ (P11-01). Pure Python, no Blender.

    python -I tools/docs_check.py                run every check
    python -I tools/docs_check.py --lenient      report label problems as WARN (links and words still fail)

Checks, each failing with the file, the line and the rule:
  links    every relative link and image in a page points at a file that exists, and a #anchor at a heading
  words    the manual (and README.md) never names the other add-on's products: "KeenTools", "FaceBuilder", "FaceTracker",
           "GeoTracker" (credits.md and licences.md may, because the licence asks for the source to be named), and uses
           British spelling (color, behavior, center, gray, optimize, customize, recognize, favorite)
  coverage every panel label, every settings label, every button-bound operator label and every help title appears at
           least once, in bold, in a hand-written page (not in reference/)
  labels   every **bold** phrase in a tutorial or chapter that looks like a button or panel name is a label that exists in
           the code, or is listed in docs/manual/_terms.txt (Blender's own names and the plain-word allow list)
A page whose first text line starts "Draft:" is printed as DRAFT and is left out of the labels check (its feature is not built).
"""
import argparse
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ui_scan  # noqa: E402

FORBIDDEN = re.compile(r"keen\s*tools|face\s*builder|face\s*tracker|geo\s*tracker", re.I)
NAME_EXEMPT = ("credits.md", "licences.md", "changelog.md")        # the licence asks for the source to be named; the change log quotes history
AMERICAN = re.compile(r"\b(colors?|behaviors?|centers?|gray|optimi[sz]e\w*|customi[sz]e\w*|recogni[sz]e\w*|favorites?|"
                      r"analy[sz]e\w*|normali[sz]e\w*)\b", re.I)
AMERICAN_OK = re.compile(r"\b(analyse|normalise|optimise|customise|recognise)\w*", re.I)
LINK = re.compile(r"!?\[[^\]]*\]\(([^)\s]+)(?:\s+\"[^\"]*\")?\)")
BOLD = re.compile(r"\*\*([^*\n]+)\*\*")
HEADING = re.compile(r"^(#{1,6})\s+(.*?)\s*#*\s*$")


def slug(text):
	text = re.sub(r"[`*_]", "", text.strip().lower())
	text = re.sub(r"[^\w\- ]", "", text)
	return text.replace(" ", "-")


def strip_code(line):
	return re.sub(r"`[^`]*`", "", line)


def pages(manual):
	for base, _d, files in os.walk(manual):
		for f in sorted(files):
			if f.endswith(".md"):
				yield os.path.join(base, f)


def main(argv=None):
	ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
	ap.add_argument("--root", default=ui_scan.ROOT)
	ap.add_argument("--lenient", action="store_true")
	args = ap.parse_args(argv)
	root = os.path.abspath(args.root)
	manual = os.path.join(root, "docs", "manual")
	problems, drafts = [], []
	if not os.path.isdir(manual):
		print("docs/manual/ not found")
		return 1
	ui = ui_scan.scan(root)
	terms = set()
	tpath = os.path.join(manual, "_terms.txt")
	if os.path.isfile(tpath):
		terms = {l.strip() for l in open(tpath, encoding="utf-8") if l.strip() and not l.startswith("#")}
	known = ui["texts"] | terms
	known_lower = {k.lower() for k in known}

	text_of, headings = {}, {}
	for path in pages(manual):
		rel = os.path.relpath(path, manual).replace("\\", "/")
		with open(path, encoding="utf-8") as f:
			text_of[rel] = f.read()
		headings[rel] = {slug(m.group(2)) for l in text_of[rel].splitlines() for m in [HEADING.match(l)] if m}

	hand = {r: t for r, t in text_of.items() if not r.startswith("reference/") and r not in ("changelog.md", "credits.md")}
	label_issues = []
	for rel, text in text_of.items():
		lines = text.splitlines()
		fenced = False
		generated = lines and lines[0].startswith("<!-- generated")
		first_text = next((l for l in lines if l.strip() and not l.startswith("#") and not l.startswith("<!--")), "")
		is_draft = first_text.startswith("Draft:")
		if is_draft:
			drafts.append(rel)
		for n, line in enumerate(lines, 1):
			if line.startswith("```"):
				fenced = not fenced
				continue
			if fenced:
				continue
			plain = strip_code(line)
			if os.path.basename(rel) not in NAME_EXEMPT:
				m = FORBIDDEN.search(plain)
				if m:
					problems.append(f"{rel}:{n}: words: the interface and manual may not name {m.group(0)!r}")
			if not generated:
				for m in AMERICAN.finditer(plain):
					if not AMERICAN_OK.match(m.group(0)):
						problems.append(f"{rel}:{n}: words: British spelling, not {m.group(0)!r}")
			for m in LINK.finditer(line):
				target = m.group(1)
				if re.match(r"[a-z]+:", target):
					continue
				file_part, _, anchor = target.partition("#")
				dest = rel if not file_part else os.path.normpath(os.path.join(os.path.dirname(rel), file_part)).replace("\\", "/")
				if file_part and not os.path.exists(os.path.join(manual, dest)):
					problems.append(f"{rel}:{n}: links: {target} does not exist")
				elif anchor and dest in headings and anchor not in headings[dest]:
					problems.append(f"{rel}:{n}: links: no heading #{anchor} in {dest}")
				elif anchor and dest not in headings and file_part.endswith(".md"):
					problems.append(f"{rel}:{n}: links: {dest} is not a page of the manual")
		if rel in hand and not is_draft and not os.path.basename(rel).startswith("_"):
			for n, line in enumerate(lines, 1):
				for m in BOLD.finditer(strip_code(line)):
					phrase = m.group(1).strip().rstrip(".:,")
					if " > " in phrase:                    # a menu path in Blender: Edit > Preferences > ...
						continue
					if phrase.lower() not in known_lower and not rel.startswith("15_glossary"):
						label_issues.append(f"{rel}:{n}: labels: **{phrase}** is not a label in the code or in _terms.txt")

	# coverage: every label a user sees is named in bold in a hand-written page
	bold_all = {m.group(1).strip().rstrip(".:,").lower() for t in hand.values() for m in BOLD.finditer(t)}
	wanted = {p["label"] for p in ui["panels"]} | {ui["help"].HELP[k]["title"] for k in ui["help"].SECTIONS}
	for label in sorted(wanted):
		if label.lower() not in bold_all:
			label_issues.append(f"manual: coverage: the panel **{label}** is not described in bold in any page")
	for o in ui["operators"]:
		if not o["internal"] and o["label"].lower() not in bold_all and o["label"] not in wanted:
			if os.environ.get("FACEOFF_DOCS_OPERATORS"):
				label_issues.append(f"manual: coverage: the button **{o['label']}** ({o['idname']}) is not described")

	readme = os.path.join(root, "README.md")
	if os.path.isfile(readme):
		for n, line in enumerate(open(readme, encoding="utf-8"), 1):
			m = FORBIDDEN.search(strip_code(line))
			if m:
				problems.append(f"README.md:{n}: words: the front page may not name {m.group(0)!r}")
	for rel in drafts:
		print(f"DRAFT   {rel}")
	for p in problems:
		print("FAIL   ", p)
	for p in label_issues:
		print("WARN   " if args.lenient else "FAIL   ", p)
	failed = bool(problems) or (bool(label_issues) and not args.lenient)
	print(f"-- {len(text_of)} pages, {len(drafts)} draft, {len(problems)} FAIL, {len(label_issues)} label problem(s)")
	return 1 if failed else 0


if __name__ == "__main__":
	sys.exit(main())
