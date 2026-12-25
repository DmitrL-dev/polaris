#!/bin/bash
# rerun.sh EXAM : build the program of an exam with rustc alone, run it with the arguments of the scored run, compare every row with our
# table and print the summary that the protocol quotes. Results go to out/EXAM/.
#   first         the first exam on real weather           feeds         forecasts of rain are the only food
#   places        one memory for all cities                together      one mind with twelve bodies
#   home          one mind and a memory of home            west          feeling the instruments of all bodies at once
#   newborn       children in new cities                   paid          thinking costs food (LINEAGES=1 for the first of 12)
#   senses        senses of its own                        line          what a line of descendants keeps
#   kin           children born with those senses
#   first-fixed, places-fixed : the first two after a repair in reading the records.
#   Six checks made after the exams: service (the US National Weather Service on rain, the agent is called she), simple (does a table of
#   eight frequencies feed the children of feeds as well?), signs (our signs, learned in the way of the agent's own senses), rulers (what
#   the usual weather of the month and hour scores alone in the cities of every exam, and regression with tuned shrinking), calendar (the
#   same usual weather over the very lives of paid and line) and gaps (our table of paid without the two cities with gaps in their records).
# rerun.sh EXAM strict : the same with a strict New Year, see "One day too many" in README.md. Compared with our tables in strict/.
# The tables of the weather come first: data/fetch.sh packed. THREADS says how many cores paid and line may use.
set -euo pipefail
cd "$(dirname "$0")"
case "${1:-}" in first|first-fixed|places|places-fixed|home|newborn|senses|kin|feeds|together|west|paid|line|service|simple|signs|rulers|calendar|gaps) ;; *) sed -n '2,/^set /{/^set /d;p;}' rerun.sh; exit 1;; esac
# Every exam has a folder of its own, so that two of them may run at the same time.
D=$PWD/data; O=$PWD/out/$1; ours=
case "${2:-}" in "") ;; strict) O=$O/strict; ours=strict/;; *) echo "after the exam only \"strict\" may stand, not \"$2\"" >&2; exit 1;; esac
[ "$1" = paid ] || LINEAGES=
trap 'echo "rerun.sh stopped, because a command failed. ./data/fetch.sh check tells whether the tables are whole" >&2' ERR
mkdir -p "$O"; export LC_ALL=C THREADS=${THREADS:-4}; bad=0
# build FOLDER PROGRAM. The strict one does not know the answers that came in 2022 to questions asked in 2021: 52,608 hours from 2016 to 2022.
build() {
  local from=$1
  ls data/hourly/*.tsv.gz > /dev/null 2>&1 || { echo "the tables of the weather are not here yet, run ./data/fetch.sh packed" >&2; exit 1; }
  [ "$P" -nt pairs.rs ] || rustc --edition 2021 -O -o "$P" pairs.rs
  if [ -n "$ours" ]; then
    from=$O/src-$2; rm -rf "$from"; mkdir "$from"; cp "$1"/*.rs "$from/"
    sed 's/out\.push(Moment {/let y8 = std::array::from_fn(|q| if h < 52_608 \&\& h + WAIT[q] >= 52_608 { 0 } else { y8[q] }); &/' "$1/weather.rs" > "$from/weather.rs"
  fi
  rustc --edition 2021 -O -A warnings -o "$O/$2" "$from/$2.rs"; }
# same MINE OURS : the same rows? Their order may differ, because the threads finish in any order.
same() {
  local a="$1.sorted" b="$1.ours"; set -- "$1" "$ours$2"; sort "$1" > "$a"; (case "$2" in *.gz) gzip -dc "$2";; *) cat "$2";; esac) | awk -F'\t' -v l="${LINEAGES:-}" 'NR==1||l==""||$1<l' | sort > "$b"
  local differ rows mine; differ=$(comm -13 "$a" "$b" | wc -l | tr -d ' '); rows=$(($(wc -l < "$b") - 1)); mine=$(($(wc -l < "$a") - 1))
  if [ "$rows" -gt 0 ] && [ "$differ" = 0 ] && [ "$mine" = "$rows" ]; then echo "$2: all $rows rows are the same"
  else echo "$2: NOT the same, $differ of our $rows rows were not found among your $mine"; bad=1; fi
  rm "$a" "$b"; }
case "$ours$1" in strict/paid|strict/gaps|strict/calendar) echo "$1 has no strict variant, see \"One day too many\" in README.md"; exit 1;; esac
# The programs of the first two exams with the repaired reading of the records.
repaired() { rm -rf "$O/fixed"; mkdir "$O/fixed"; cp first-exam/*.rs "$O/fixed/"; cp first-exam/fixed/weather.rs "$O/fixed/"; }
P=$O/pairs
case "$1" in
first|first-fixed)
  F=first-exam; T=$F; N=exam; if [ "$1" = first-fixed ]; then repaired; F=$O/fixed; T=first-exam/fixed; N=fixed; fi
  build "$F" exam; "$O/exam" "$D" 2016 2021 2022 2025 12 4 > "$O/${N}_a.tsv"; "$O/exam" "$D" 2016 2021 2022 2025 12 16 > "$O/${N}_b.tsv"
  for x in a b; do same "$O/${N}_$x.tsv" $T/exam_$x.tsv; bash first-exam/sum_exam.sh "$P" "$O/${N}_$x.tsv"; done;;
places|places-fixed)
  F=first-exam; T=$F; N=places; if [ "$1" = places-fixed ]; then repaired; F=$O/fixed; T=first-exam/fixed; N=fixed_places; fi
  build "$F" places; "$O/places" "$D" 2016 2021 2022 2025 12 8 16 > "$O/$N.tsv" 2> "$O/${N}_thoughts.txt"
  same "$O/$N.tsv" $T/places.tsv; bash first-exam/sum_minds.sh "$P" "$O/$N.tsv" mind apart placed mind placed jumbled placed apart;;
home)
  build home homes; "$O/homes" "$D" 2016 2021 2022 2025 15 15 16 > "$O/homes_a.tsv" 2> /dev/null; "$O/homes" "$D" 2016 2021 2022 2025 15 15 48 > "$O/homes_b.tsv" 2> /dev/null
  for x in a b; do same "$O/homes_$x.tsv" home/homes_$x.tsv; bash home/sum_minds.sh "$P" "$O/homes_$x.tsv" home apart home mind home stranger home placed; done;;
newborn)
  build home newborn; "$O/newborn" "$D" fresh 16 > "$O/newborn.tsv"; same "$O/newborn.tsv" home/newborn.tsv; bash home/sum_newborn.sh "$P" "$O/newborn.tsv";;
senses)
  build own-senses invent; for x in "a 4" "b 16"; do set -- $x; "$O/invent" "$D" 2016 2021 2022 2025 third "$2" 200 > "$O/invent_$1.tsv" 2> "$O/invent_$1_thoughts.txt"
  same "$O/invent_$1.tsv" own-senses/invent_$1.tsv; bash own-senses/sum_invent.sh "$P" "$O/invent_$1.tsv"; done;;
kin)
  build own-senses kin; for x in 4 16; do "$O/kin" "$D" third $x 200 > "$O/kin_$x.tsv" 2> "$O/kin_${x}_thoughts.txt"
  same "$O/kin_$x.tsv" own-senses/kin_$x.tsv; bash own-senses/sum_kin.sh "$P" "$O/kin_$x.tsv"; done;;
feeds)
  build own-senses feeds; "$O/feeds" "$D" third 60 0.2 > "$O/feeds.tsv" 2> /dev/null; same "$O/feeds.tsv" own-senses/feeds.tsv; bash own-senses/sum_feeds.sh "$P" "$O/feeds.tsv";;
simple)
  build own-senses simple; "$O/simple" "$D" > "$O/simple.tsv"; cut -f2,3,5- "$O/simple.tsv" | grep always | sort > "$O/simple.always"
  T=${ours}own-senses/feeds.tsv
  if cut -f2,3,5,6,10 $T | grep always | sort | cmp -s - "$O/simple.always"; then echo "going out at every step ends as in $T, all 432 lives"; else echo "NOT the same lives as in $T"; bad=1; fi
  # The share of the children alive after a year, by city; then the difference to those of the exam.
  (cut -f1-6 "$O/simple.tsv" | grep -v always; grep -w -e heir -e heir_still $T | cut -f1-6) | awk -F'\t' 'NR==1{print "series\tworld\tarm\talive";next}{k=$1"\t"$2"\t"$3;n[k]++;s[k]+=$6}END{for(k in n)printf "%s\t%.4f\n",k,s[k]/n[k]}' > "$O/simple.cities"
  awk -F'\t' 'NR>1{n[$3]++;s[$3]+=$4}END{for(k in n)printf "%-10s %.3f alive after a year, in %d cities\n",k,s[k]/n[k],n[k]}' "$O/simple.cities" | sort; "$P" "$O/simple.cities" 4 heir table heir_still table;;
together)
  build own-senses together; "$O/together" "$D" third 40 0.2 > "$O/together.tsv"; same "$O/together.tsv" own-senses/together.tsv; bash own-senses/sum_together.sh "$P" "$O/together.tsv";;
signs)
  build own-senses signs; for x in "a 4" "b 16"; do set -- $x; "$O/signs" "$D" "$2" > "$O/signs_$1.tsv"; echo "table $1 of the exam senses:"
  awk -F'\t' 'NR==1{print "series\tworld\tarm\ta\tskill"}FNR==1||$3=="a coin"{next}NR==FNR{s[$2 "\tsigns"]+=$4/8;next}{s[$2 "\town"]+=$7/8;s[$2 "\tgiven"]+=$6/8}END{for(k in s)printf "w\t%s\t0\t%.6f\n",k,s[k]}' "$O/signs_$1.tsv" ${ours}own-senses/invent_$1.tsv > "$O/three_$1.tsv"
  awk -F'\t' 'NR>1{n[$3]++;s[$3]+=$5}END{for(k in n)printf "  %-6s %.3f\n",k,s[k]/n[k]}' "$O/three_$1.tsv" | sort; "$P" "$O/three_$1.tsv" 5 own signs signs given own given; done;;
rulers)
  repaired; build "$O/fixed" rulers; "$O/rulers" "$D" > "$O/rulers.tsv"; T=${ours:-.}; bash first-exam/sum_rulers.sh "$P" "$O/rulers.tsv" "${T%/}";;
calendar)
  # A copy of paid.rs that hands every question of a living body over to calendar.rs.
  mkdir -p "$O/src"; cp paid-thinking/*.rs "$O/src/"; at='if root\[q\]\.thoughts\.is_empty() && m\.parts\[q\]\.uses\.is_empty() { continue; }'
  (sed -e 's/^fn main() {/fn exam() {/' -e "s/^ *$at/usual(city, w.born, t, q, y[q], unsure); &/" paid-thinking/paid.rs; cat paid-thinking/calendar.rs) > "$O/src/calendar.rs"
  build "$O/src" calendar; "$O/calendar" "$D" paid-thinking/lineages > "$O/calendar.tsv"
  # The lives must be those of the exams, down to the last digit of what was understood.
  gzip -dc paid-thinking/test.tsv.gz | awk -F'\t' '$7=="hers"{print "paid",$1,$2,$8,$11}' > "$O/ours"; awk -F'\t' '$3=="care"&&($2~/^1,1,/){print "line",$2,$1,$4,$6}' paid-thinking/long.tsv >> "$O/ours"
  awk -F'\t' 'NR>1{print $1,$2,$3,$5,$6}' "$O/calendar.tsv" | sort > "$O/mine"
  if sort "$O/ours" | cmp -s - "$O/mine"; then echo "the lives of hers and care are those of the exams, all $(wc -l < "$O/mine" | tr -d ' ')"; else echo "NOT the lives of the exams"; bad=1; fi
  bash paid-thinking/sum_calendar.sh "$O/calendar.tsv";;
service)
  build own-senses service; [ "$(ls data/mos | grep -c '_202[2-5]\.tsv\.gz$')" = 48 ] || { echo "not all 48 files with the forecasts of the Weather Service are here, run ./data/fetch.sh mos" >&2; exit 1; }
  "$O/service" "$D" > "$O/service.tsv"; same "$O/service.tsv" own-senses/service.tsv
  awk -F'\t' 'NR>1{n[$3]++;s[$3]+=$5}END{for(k in n)printf "%-8s %.3f in %d cities\n",k,s[k]/n[k],n[k]}' "$O/service.tsv"; "$P" "$O/service.tsv" 5 service she both service;;
west)
  build west far; "$O/far" "$D" fourth 300 "$O/words.tsv" > "$O/far.tsv" 2> /dev/null; same "$O/far.tsv" west/far.tsv; same "$O/words.tsv" west/words.tsv
  bash west/sum_far.sh "$P" "$O/far.tsv"; bash west/sum_whom.sh "$P" "$O/words.tsv";;
paid)
  build paid-thinking paid; WORLDS=240 "$O/paid" "$D" test fifth paid-thinking/lineages "1,2,800,120,12;1,2,800,-,800;1,3,2000,120,12;1,3,800,90,12;1,3,800,60,12" "${LINEAGES:-12}" > "$O/test.tsv"
  same "$O/test.tsv" paid-thinking/test.tsv.gz; bash paid-thinking/sum_paid.sh "$O/test.tsv"
  [ "${LINEAGES:-12}" != 1 ] || echo "One lineage gives no interval: these brackets only repeat the difference.";;
gaps)
  mkdir -p "$O/gaps"; cp paid-thinking/*.rs "$O/gaps/"; (sed 's/^fn main() {/fn exam() {/' paid-thinking/paid.rs; cat paid-thinking/gaps.rs) > "$O/gaps/gaps.rs"
  rustc --edition 2021 -O -A warnings -o "$O/gaps/gaps" "$O/gaps/gaps.rs"; "$O/gaps/gaps" > "$O/gaps/families.tsv"
  gzip -dc paid-thinking/test.tsv.gz | awk -F'\t' 'NR==FNR{dear[$1,$2]=$3;bodies[$1,$2]=$4;next}FNR==1{print;next}($1,$2) in dear{if($3!=dear[$1,$2]||$6!=bodies[$1,$2]){print "another world" > "/dev/stderr";exit 1}print}' "$O/gaps/families.tsv" - > "$O/gaps/test.tsv"
  build paid-thinking looks; echo "steps of 2022 to 2025 that allow a look, in the two cities:"
  awk -F'\t' '$5=="fifth"{print $1 "\t" $4}' data/stations.tsv | "$O/looks" "$D" 2022 2025 | awk -F'\t' 'NR==FNR{n[$1]=$2;next}$2<0.8{print "  " n[$1] ": " $3}' data/stations.tsv -
  echo "$(wc -l < "$O/gaps/families.tsv" | tr -d ' ') families of 2880 never lived there"; bash paid-thinking/sum_paid.sh "$O/gaps/test.tsv";;
line)
  build paid-thinking paid; WORLDS=96 "$O/paid" "$D" long fifth 1,1,250,-,250 1,1,500,-,500 1,3,800,90,12 > "$O/long.tsv"
  same "$O/long.tsv" paid-thinking/long.tsv; bash paid-thinking/sum_long.sh "$O/long.tsv";;
esac
exit $bad
