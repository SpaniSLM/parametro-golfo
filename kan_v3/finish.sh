set -eu
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4
R=$PWD/resultados/kan_v3
export TMPDIR="$R/.private" HF_MODULES_CACHE="$R/.private/modules"
V=../parametro-golfo/.venv/bin/python
for mode in pilot full; do
  PYTHONPATH=resultados/kan_minigolfo/hub "$V" kan_v3/job_record.py "$mode"
done
sha256sum -c "$R/frozen.sha256"
"$V" kan_v3/check_saved.py "$R"/s101/ck_* > "$R/saved-checks.log"
"$V" -m kan_v3.verify > "$R/verification.log" 2>&1
"$V" -m kan_v3.diagnose > "$R/diagnose.log" 2>&1
"$V" -m kan_v3.compare
(
 cd "$R"
 find . -name .private -prune -o -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 sha256sum > SHA256SUMS
)
D=../parametro-golfo/resultados/kan_v3
rsync -a --exclude=.private "$R/" "$D/"
(cd "$D"; test -z "$(find . -name .private -print -quit)"; sha256sum -c SHA256SUMS)
