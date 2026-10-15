# Temporary: convert bis.json best_in_slot lists -> strings and add "note" to every entry.
import re, json

path = "data/bis.json"
text = open(path, encoding="utf-8").read()

# 1+2: "best_in_slot": [] -> ""  and  [CC CD CORRO] -> "CC CD CORRO" (fixes quoting)
def conv(m):
    inner = m.group(1).strip()
    if inner:
        return '"best_in_slot": "' + " ".join(inner.split()) + '",'
    return '"best_in_slot": "",'

text = re.sub(r'"best_in_slot": \[([^\]]*)\],', conv, text)

# 3: append "note": "" after every "replacement" line
text, n = re.subn(r'("replacement": [^\n]*)\n  \}', r'\1,\n    "note": ""\n  \}', text)
print(f"replacement lines updated: {n}")

open(path, "w", encoding="utf-8").write(text)

# Validate
d = json.load(open(path, encoding="utf-8"))
bad = [(k, v) for k, v in d.items()
       if set(v.keys()) != {"best_in_slot", "negative", "replacement", "note"}
       or not isinstance(v["best_in_slot"], str)]
print(f"entries: {len(d)}  invalid: {len(bad)}")
for k, v in bad[:10]:
    print("  BAD:", k, v)
filled = sum(1 for v in d.values() if v["best_in_slot"] or v["negative"] or v["replacement"])
print(f"entries with data filled: {filled}")
