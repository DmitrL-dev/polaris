#!/bin/bash
# sum_together.sh PAIRC FILE: three births of a quarter are one unit, for they live through much the same weather.
t=$(mktemp); awk -F'\t' 'BEGIN{OFS="\t";print "series","world","arm","a","year","alive"}NR>1{k="w" OFS int($2/3) OFS $3;n[k]++;y[k]+=$5;a[k]+=$6}END{for(k in n)print k,0,y[k]/n[k],a[k]/n[k]}' "$2" > "$t"
awk -F'\t' 'NR>1{y[$3]+=$5;a[$3]+=$6;n[$3]++}END{for(k in n)printf "%-10s alive after a year %.3f year lived %.3f quarters %d\n",k,a[k]/n[k],y[k]/n[k],n[k]}' "$t" | sort -V
for c in 6 5; do echo "$([ $c = 6 ] && echo 'alive after a year' || echo 'share of the year lived')"; "$1" "$t" $c one12 apart12 one12 muddled12 one12 one1 one12 one3 one6 one1; done; rm "$t"
