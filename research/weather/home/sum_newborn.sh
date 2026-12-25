#!/bin/bash
# sum_newborn.sh PAIRS TABLE : what an heir and an empty child know at birth, after so many looks, and at the end of childhood (999 in the table).
for a in 0 180 365 999; do t=$(mktemp); awk -F'\t' -v a=$a 'NR==1||$4==a' "$2" > "$t"
echo "$([ $a = 999 ] && echo "at the end of childhood" || echo "after $a looks"): $(awk -F'\t' 'NR>1{n[$3]++;s[$3]+=$5;c[$3]+=$6}END{for(k in n)printf "%s %.3f, the coin %.4f (%d cities)  ",k,s[k]/n[k],c[k]/n[k],n[k]}' "$t")"; "$1" "$t" 5 heir false heir blank; rm "$t"; done
# Does its own life add to what it was born with? After 365 looks, where there are so many, and at the end of childhood.
for a in 365 999; do t=$(mktemp); n=$([ $a = 999 ] && echo at_the_end || echo after_365)
awk -F'\t' -v OFS='\t' -v a=$a -v n=$n 'NR==FNR{if($3=="heir"&&$4==a)has[$2]=1;next}FNR==1{print;next}$3=="heir"&&($4==0||$4==a)&&($2 in has){print $1,$2,($4==0?"at_birth":n),$4,$5}' "$2" "$2" > "$t"; "$1" "$t" 5 $n at_birth; rm "$t"; done
