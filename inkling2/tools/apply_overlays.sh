#!/usr/bin/env bash
# tools/apply_overlays.sh TREE [GLOB]: the overlays patches/GLOB (default p100-*.tar.gz; in order, later ones over
# earlier ones) onto TREE, copying only the files whose content differs and giving them a fresh mtime, so ninja
# rebuilds exactly what changed (tar's own mtimes come from another machine's clock and can be older than the last
# build here).  llama-*.tar.gz overlays go onto the pinned llama.cpp tree.
source "$HOME/Inkling2-P100/lib.sh"
T=$1; G=${2:-p100-*.tar.gz}
W="$BASE/src/overlay-staging/$(basename "$T")"; mkdir -p "$W"
for o in $(ls -1 "$BASE"/patches/$G 2>/dev/null | sort); do tar xzf "$o" -C "$W"; done
n=0
while IFS= read -r -d '' f; do
  rel=${f#"$W"/}
  if ! cmp -s "$f" "$T/$rel"; then
    mkdir -p "$(dirname "$T/$rel")"; cp "$f" "$T/$rel"; touch "$T/$rel"; n=$((n + 1)); echo "  updated $rel"
  fi
done < <(find "$W" -type f -print0)
echo "overlays $G: $n files updated"
