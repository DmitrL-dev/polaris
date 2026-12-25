#!/bin/bash
# The hourly tables that the exams read. Run one of these before ../rerun.sh:
#   ./fetch.sh packed         all of them, 57 MB, from the release v0.2.0 of this repository
#   ./fetch.sh noaa SET ...   the same, made anew from NOAA's own files; SET: first home third fourth fifth (see stations.tsv).
#                             About 13 MB to download for a station and year, which leaves a table of about 80 KB.
#   ./fetch.sh mos            forecasts of the US National Weather Service, kept by the Iowa Environmental Mesonet
#   ./fetch.sh check          compare the tables that are here with SOURCES.tsv
set -euo pipefail
cd "$(dirname "$0")"; mkdir -p hourly mos
PACKED=${PACKED:-https://github.com/DmitrL-dev/polaris/releases/download/v0.2.0/weather-tables.tar}
SUM=bd729ec349986448c31e07e976929eb698d672f30e606a3cf690dfdf759434eb
sha() { if command -v sha256sum > /dev/null; then sha256sum; else shasum -a 256; fi | cut -c1-64; }
# One line for every routine report (FM-15) of the airport; the thickest of the cloud layers in eighths of the sky.
table() { awk -F'|' -v OFS='\t' '
NR==1{for(i=1;i<=NF;i++)c[$i]=i; print "time","temp","dew","slp","wdir","wspd","prec","vis","sky"; next}
$c["temperature_Report_Type"]!~/FM.?15/{next}
{k=0; for(i=1;i<=4;i++){v=$c["sky_cover_summation_" i]; if(match(v,/:[0-9][0-9]/)){n=substr(v,RSTART+1,2)+0; if(n>k&&n<=8)k=n}}
 print substr($c["DATE"],1,16),$c["temperature"],$c["dew_point_temperature"],$c["sea_level_pressure"],$c["wind_direction"],$c["wind_speed"],$c["precipitation"],$c["visibility"],k}'; }
case "${1:-}" in
packed)
  curl -fL --retry 3 -o tables.part "$PACKED"
  [ "$(sha < tables.part)" = "$SUM" ] || { echo "the sum of the file is not the one we published" >&2; exit 1; }
  tar xf tables.part; rm tables.part; echo "$(ls hourly | wc -l) tables, $(ls mos | wc -l) files of forecasts";;
noaa)
  shift; [ $# -gt 0 ] || { echo "which set? first home third fourth fifth" >&2; exit 1; }
  for set in "$@"; do cut -f1 SOURCES.tsv | sed 1d | grep -qx -- "$set" || { echo "no such set: $set" >&2; exit 1; }; done
  for set in "$@"; do awk -F'\t' -v s="$set" 'NR>1&&$1==s{print $2,$3,$4,$6}' SOURCES.tsv | while read -r id year sum url; do
    o=hourly/${id}_$year.tsv.gz; [ -s "$o" ] && continue
    # First the whole file, then the table: what curl has once sent into a pipe it cannot take back when it tries again.
    curl -sfL --retry 3 -m 900 -o whole.part "$url" && table < whole.part | gzip -9 > "$o.part" || { rm -f "$o.part" whole.part; echo "failed: $url" >&2; continue; }
    rm whole.part; mv "$o.part" "$o"; [ "$(gzip -dc "$o" | sha)" = "$sum" ] || echo "$id $year: NOAA's file has changed since we took it"
    echo "$id $year"; sleep 1; done; done; exec bash fetch.sh check;;
mos)
  for icao in PAJN PHTO KELP KOKC KCLT KPDX KRNO KTPA KCLE KMCI KSAT KCAR; do for year in 2022 2023 2024 2025; do
    o=mos/${icao}_$year.tsv.gz; [ -s "$o" ] && continue
    curl -sf --retry 3 --retry-delay 20 -m 600 -o whole.part "https://mesonet.agron.iastate.edu/cgi-bin/request/mos.py?station=$icao&model=GFS&sts=$year-01-01T00:00Z&ets=$((year+1))-01-01T00:00Z&format=csv" &&
      awk -F, 'NR==1{for(i=1;i<=NF;i++)c[$i]=i;p=("p06" in c)?c["p06"]:10;next}$p!=""{print substr($1,1,13) "\t" substr($2,1,13) "\t" $p}' whole.part | gzip -9 > "$o.part" && mv "$o.part" "$o" || { rm -f "$o.part"; echo "failed: $icao $year" >&2; }
    rm -f whole.part
    sleep 3; done; done; n=$(ls mos | grep -c '_202[2-5]\.tsv\.gz$'); echo "$n of 48 files of forecasts are here"; [ "$n" = 48 ];;
check)
  n=0; bad=0; while read -r id year sum; do o=hourly/${id}_$year.tsv.gz; [ -s "$o" ] || continue
    n=$((n+1)); [ "$(gzip -dc "$o" | sha)" = "$sum" ] || { echo "$id $year differs"; bad=$((bad+1)); }; done < <(awk -F'\t' 'NR>1{print $2,$3,$4}' SOURCES.tsv)
  echo "$n of $(($(wc -l < SOURCES.tsv) - 1)) tables are here, $bad differ from ours"; [ "$bad" = 0 ];;
*) sed -n '2,7p' fetch.sh; exit 1;;
esac
