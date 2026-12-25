#!/bin/bash
# sum_minds.sh PAIRS TABLE A B [C D ...] : places.tsv and homes_*.tsv: the mean of every mind, in cities it knew and in new ones; then paired
# differences by city among the known ones.
t=$(mktemp); awk -F'\t' 'NR==1||$7==0' "$2" > "$t"
awk -F'\t' 'NR>1{k=$3;a[k]=1;n[k,$7]++;s[k,$7]+=$5;c[k]+=$6;m[k]++}END{for(k in a){printf "%-9s known cities %.3f",k,s[k,0]/n[k,0];if(n[k,1])printf "   new cities %.3f",s[k,1]/n[k,1];printf "   the coin %.4f\n",c[k]/m[k]}}' "$2" | sort
"$1" "$t" 5 "${@:3}"; rm "$t"
