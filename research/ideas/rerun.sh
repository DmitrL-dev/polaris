#!/bin/bash
# rerun.sh TRIAL : build the program of a trial with rustc alone, run it with the arguments of the scored run, compare every row with our
# table and print the summary that the protocol quotes. Results go to out/TRIAL/.
#   wishes    what she takes when people bring gifts, asked of the twelve lineages that we raised
#   raise     the lineages themselves, about eight minutes each on two cores; LINEAGES=1 raises the first alone
#   trial     do plain ideas about one city feed her? A trial before the contests, without a pass criterion
#   first     the contests of ideas, the scored run that failed
#   second    the same measured anew, the scored run that passed
# The tables of the weather come first: ../weather/data/fetch.sh packed. THREADS says how many cores may be used.
set -euo pipefail
cd "$(dirname "$0")"
case "${1:-}" in wishes|raise|trial|first|second) ;; *) sed -n '2,/^set /{/^set /d;p;}' rerun.sh; exit 1;; esac
W=$PWD/../weather; D=$W/data; O=$PWD/out/$1; export LC_ALL=C THREADS=${THREADS:-4}; bad=0
trap 'echo "rerun.sh stopped, because a command failed. ../weather/data/fetch.sh check tells whether the tables are whole" >&2' ERR
ls "$D"/hourly/*.tsv.gz > /dev/null 2>&1 || { echo "the tables of the weather are not here yet, run ../weather/data/fetch.sh packed" >&2; exit 1; }
# What she has learned about how to live: the first lineage of the exam "paid".
SAGE=$W/paid-thinking/lineages/hers0.tsv
mkdir -p "$O"
# build FOLDER PROGRAM. senses.rs and weather.rs are those of the exam "paid".
build() { mkdir -p "$O/src"; cp "$1/$2.rs" "$W/paid-thinking/senses.rs" "$W/paid-thinking/weather.rs" "$O/src/"; rustc --edition 2021 -O -A warnings -o "$O/$2" "$O/src/$2.rs"; }
# same MINE OURS : the same rows? Their order may differ, because the threads finish in any order.
same() {
  local differ rows mine; sort "$1" > "$O/mine.sorted"; sort "$2" > "$O/ours.sorted"
  differ=$(comm -13 "$O/mine.sorted" "$O/ours.sorted" | wc -l | tr -d ' '); rows=$(wc -l < "$2" | tr -d ' '); mine=$(wc -l < "$1" | tr -d ' ')
  if [ "$rows" -gt 0 ] && [ "$differ" = 0 ] && [ "$mine" = "$rows" ]; then echo "$2: all $rows rows are the same"
  else echo "$2: NOT the same, $differ of our $rows rows were not found among your $mine"; bad=1; fi
  rm "$O/mine.sorted" "$O/ours.sorted"; }
case "$1" in
wishes)
  build wishes wishes; "$O/wishes" "$D" ask wishes/lineages 12 0.29 > "$O/ask.txt"; same "$O/ask.txt" wishes/ask.txt
  for l in 0 1 2 3 4 5 6 7 8 9 10 11; do "$O/wishes" "$D" exam fourth wishes/lineages $l > "$O/exam_$l.txt"; same "$O/exam_$l.txt" wishes/exam_$l.txt; done
  python3 -I wishes/wishes_score.py "$O";;
raise)
  build wishes wishes; mkdir -p "$O/lineages"
  for ((l = 0; l < ${LINEAGES:-12}; l++)); do KINDS=1 LINES=1000 GENERATIONS=4 "$O/wishes" "$D" raise "$O/lineages" $l; same "$O/lineages/hers$l.tsv" wishes/lineages/hers$l.tsv; done;;
trial)
  build trial ideas; "$O/ideas" "$D" "$SAGE" 1500 > "$O/ideas.tsv"; same "$O/ideas.tsv" trial/ideas.tsv
  awk -F'\t' 'NR > 1 && $1 != "everywhere" { n++; ate += $3; more += $7; fed += $7 > 0; held += $6 > 0 } END { printf "the best idea for each question: %+.1f%% food in 2025, %d of %d brought food, %d pointed the right way\n", 100 * more / ate, fed, n, held }' "$O/ideas.tsv";;
first|second)
  build "contest/$1" guests; run=exam; [ "$1" = first ] || run=exam2
  "$O/guests" "$D" $run "$SAGE" 12 > "$O/exam.tsv"; same "$O/exam.tsv" "contest/$1/exam.tsv"; python3 -I contest/guests_score.py "$O/exam.tsv";;
esac
exit $bad
