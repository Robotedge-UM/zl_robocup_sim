#!/usr/bin/env bash
# Register a robot_rl_manager policy (a soccer-policies version folder: <name>.onnx, <name>.yaml, <name>.py, MODEL.md)
# in a COPY of an extracted zl_robot release, the way docs/model-registry.md of the release describes (config/model in
# the package share dir, the adapter in robot_rl_manager.policy.adapters, a row in config/humanoid/rl_models.csv).
#
#   tools/install_policy.sh <policy_dir> <runtime_copy> [--hub]
#   ZL_RUNTIME=<runtime_copy> docker/sim.sh ...
#
# Make the copy once with hard links (cheap; the original release is never written to):
#   cp -al ~/.cache/zl_robot/1.2.28/x/zl_robot-1.2.28-linux-amd64 ~/.cache/zl_robot/1.2.28-robotedge
# Files this script changes are replaced (new inode), never edited in place, so the hard-linked original stays intact.
set -euo pipefail
src="$(cd "${1:?policy_dir}" && pwd)"; rt="$(cd "${2:?runtime_copy}" && pwd)"; hub="${3:-}"
name="$(basename "$(ls "$src"/*.onnx | head -n1)" .onnx)"
share="$rt/install/robot_rl_manager/share/robot_rl_manager"
pkg="$rt/install/robot_rl_manager/lib/python3.10/site-packages/robot_rl_manager"
[[ -d "$share" && -d "$pkg/policy/adapters" ]] || { echo "not a zl_robot release: $rt" >&2; exit 1; }
put() { rm -f "$2"; cp "$1" "$2"; }   # replace, never write through a hard link
put "$src/$name.onnx" "$share/model/$name.onnx"
put "$src/$name.yaml" "$share/config/$name.yaml"
put "$src/$name.py" "$pkg/policy/adapters/$name.py"
csv="$rt/config/humanoid/rl_models.csv"
# extra model names sharing the onnx / adapter (e.g. z01_shot next to z01_pass): one more <alias>.yaml + MODEL.md row each
for y in "$src"/*.yaml; do
  m="$(basename "$y" .yaml)"
  [[ "$m" == "$name" ]] || put "$y" "$share/config/$m.yaml"
  row="$(grep -m1 "^$m," "$src/MODEL.md")" || { echo "no registry row for $m in MODEL.md" >&2; exit 1; }
  { grep -v "^$m," "$csv"; echo "$row"; } > "$csv.new"; rm -f "$csv"; mv "$csv.new" "$csv"
done
if [[ "$hub" == --hub ]]; then
  y="$rt/config/humanoid/rl_models.yaml"
  python3 - "$y" "$name" <<'PY'
import re, sys
p, n = sys.argv[1], sys.argv[2]
s = open(p, encoding="utf-8").read()
m = re.search(r"^(\s*hubs:\s*)\[(.*?)\]", s, re.M)
items = [x.strip().strip('"\'') for x in m.group(2).split(",") if x.strip()]
if n not in items:
    items.append(n)
s = s[:m.start()] + m.group(1) + "[" + ", ".join(f'"{x}"' for x in items) + "]" + s[m.end():]
open(p + ".new", "w", encoding="utf-8").write(s)
PY
  rm -f "$y"; mv "$y.new" "$y"
fi
echo "installed $name into $rt"
