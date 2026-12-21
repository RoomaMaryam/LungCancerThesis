"""Print a compact outline of ONE AIM xml file (read-only), to see what annotations it holds.

  python scripts/peek_aim.py "C:\\TCIA\\aim\\AIM_files_updated-11-10-2020\\AMC-003.xml" --max 150
Skips ids/dates/equipment noise; shows indentation, tag, and the useful attributes.
"""
import argparse
import xml.etree.ElementTree as ET

SKIP = {"uniqueIdentifier", "dateTime", "user", "equipment", "person", "birthDate", "name", "loginName",
        "roleInTrial", "manufacturerName", "manufacturerModelName", "softwareVersion", "ethnicGroup"}
KEEP_ATTR = ("code", "codeSystem", "value", "label", "unitOfMeasure", "dataType")


def walk(e, depth, out):
    tag = e.tag.split("}")[-1]
    if tag in SKIP and depth > 1:
        return
    attrs = " ".join(f"{k}={e.attrib[k]!r}" for k in KEEP_ATTR if e.attrib.get(k) not in (None, ""))
    txt = (e.text or "").strip()
    out.append("  " * depth + tag + (f"  {attrs}" if attrs else "") + (f"  text={txt!r}" if txt else ""))
    for c in e:
        walk(c, depth + 1, out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("xml")
    ap.add_argument("--max", type=int, default=150)
    a = ap.parse_args()
    out = []
    walk(ET.parse(a.xml).getroot(), 0, out)
    print(f"{len(out)} lines in outline (showing first {a.max})")
    print("\n".join(out[: a.max]))


if __name__ == "__main__":
    main()