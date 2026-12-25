#!/bin/bash
# sum_kin.sh PAIRC FILE
t=$(mktemp)
awk -F'\t' -v t="$t" 'BEGIN{split("birth adult blank false false_adult given_birth",n," ");print "series\tworld\tarm\ta\tskill">t}NR==1{next}{k=$3;for(i=4;i<=9;i++)s[k,i]+=$i;c[k]++;h[k]=$10;if(k!="a coin"){for(i=4;i<=9;i++)w[$2,i]+=$i/8;p[$2]=1}}END{printf "%-18s","ask";for(i=1;i<=6;i++)printf " %11s",n[i];print "  thoughts";for(k in c){printf "%-18s",k;for(i=4;i<=9;i++)printf " %11.3f",s[k,i]/c[k];printf "  %d\n",h[k]}printf "%-18s","ALL EIGHT";for(i=4;i<=9;i++){x=0;m=0;for(q in p){x+=w[q,i];m++}printf " %11.3f",x/m}print "  places",m;for(q in p)for(i=4;i<=9;i++)print "w\t"q"\t"n[i-3]"\t0\t"w[q,i]>t}' "$2"
"$1" "$t" 5 birth false birth blank birth given_birth adult birth adult false_adult adult blank; rm "$t"
