#!/usr/bin/env bash
# tools/cli.sh OUTDIR LABEL IDS_FILE MAX_NEW MODEL [engine args...]: one strata-poly CLI run (engine start + one
# request), greedy; stderr/stdout/text into OUTDIR/LABEL.*; prints the engine's summary lines.
source "$HOME/Inkling2-P100/lib.sh"
R=$1; L=$2; IDS=$3; N=$4; M=$5; shift 5
B="$BASE/src/build-sm60"; T="$BASE/src/polystrata-inkling2"; PY=/mnt/models/strata/Strata-0.2.11/.venv/bin/python
mkdir -p "$R"
/usr/bin/time -f "wall %e s, max RSS %M KB" "$B/strata-poly" --model "$M" --max-context 32768 --threads 20 \
   --tokens "$(cat "$IDS")" --max-new "$N" --temperature 0 "$@" > "$R/$L.out" 2> "$R/$L.err"
rc=$?
echo "[$L] rc=$rc $(grep -E 'loaded in' "$R/$L.err" | tail -1 | sed 's/strata-poly: //')"
echo "[$L] $(grep -E '^prompt [0-9]+ tokens' "$R/$L.err" | tail -1)"
grep -E "^wall|rror|what\(\)|terminate" "$R/$L.err" | tail -3 | sed "s/^/[$L] /"
"$PY" "$BASE/tools/tok.py" "$BASE/pack" "$T" --decode "$(head -c 40000 "$R/$L.out")" > "$R/$L.txt" 2>/dev/null
echo "[$L] text: $(head -c 300 "$R/$L.txt" | tr '\n' ' ')"
