#!/bin/bash
# sum_feeds.sh PAIRC FILE: mean over the births of a city first, then paired differences by city.
t=$(mktemp); awk -F'\t' 'BEGIN{OFS="\t";print "series","world","arm","a","year","alive","food","out","wet"}NR>1{k=$1 OFS $2 OFS $3;n[k]++;for(i=5;i<=9;i++)s[k,i]+=$i}END{for(k in n){printf "%s\t0",k;for(i=5;i<=9;i++)printf "\t%.4f",s[k,i]/n[k];print ""}}' "$2" > "$t"
awk -F'\t' 'NR>1{n[$3]++;for(i=5;i<=9;i++)s[$3,i]+=$i}END{printf "%-11s %10s %10s %10s %6s %6s\n","who","year lived","alive","food","out","wet";for(k in n){printf "%-11s",k;printf " %10.3f %10.3f %10.3f %6.2f %6.2f",s[k,5]/n[k],s[k,6]/n[k],s[k,7]/n[k],s[k,8]/n[k],s[k,9]/n[k];print "  cities",n[k]}}' "$t" | sort -k2 -rn
for c in 6 5; do echo "$([ $c = 6 ] && echo 'alive after a year' || echo 'share of the year lived')"; "$1" "$t" $c heir false heir blank heir usual heir heir_still heir always; done; rm "$t"
