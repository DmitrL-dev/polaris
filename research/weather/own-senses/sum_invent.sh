#!/bin/bash
# sum_invent.sh PAIRC FILE: skill by question, then paired differences by place of the mean over the eight questions.
t=$(mktemp)
awk -F'\t' -v t="$t" 'BEGIN{split("pairs line given own random ghost",n," ");print "series\tworld\tarm\ta\tskill">t}NR==1{next}{k=$3;for(i=4;i<=10;i++)s[k,i]+=$i;c[k]++;if(!(k in o)){o[k]=1;ord[++z]=k}if(k!="a coin"){for(i=4;i<=9;i++)w[$2,i]+=$i/8;p[$2]=1}}END{printf "%-18s",  "ask";for(i=1;i<=6;i++)printf " %7s",n[i];print "  thoughts";for(j=1;j<=z;j++){k=ord[j];printf "%-18s",k;for(i=4;i<=9;i++)printf " %7.3f",s[k,i]/c[k];printf "  %.0f\n",s[k,10]/c[k]}printf "%-18s","ALL EIGHT";for(i=4;i<=9;i++){x=0;m=0;for(q in p){x+=w[q,i];m++}printf " %7.3f",x/m}print "  places",m;for(q in p)for(i=4;i<=9;i++)print "w\t"q"\t"n[i-3]"\t0\t"w[q,i]>t}' "$2"
"$1" "$t" 5 own given own pairs own line own random own ghost; rm "$t"
