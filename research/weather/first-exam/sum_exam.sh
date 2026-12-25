#!/bin/bash
# sum_exam.sh PAIRS TABLE : the mean over cities and the eight questions, the coin apart; then paired differences by city.
t=$(mktemp); awk -F'\t' -v t="$t" 'BEGIN{print "series\tworld\tarm\ta\tskill">t}NR==1{for(i=4;i<=10;i++)n[i]=$i;next}$2=="a coin"{c++;for(i=4;i<=10;i++)k[i]+=$i;next}
{m++;p[$1]=1;for(i=4;i<=10;i++){s[i]+=$i;w[$1,i]+=$i/8}}END{for(i=4;i<=10;i++)printf "%-17s %7.3f   the coin %7.4f\n",n[i],s[i]/m,k[i]/c;for(x in p)for(i=4;i<=10;i++)printf "w\t%s\t%s\t0\t%.6f\n",x,n[i],w[x,i]>t}' "$2"
"$1" "$t" 5 grown one_sign grown usual grown ghost grown as_is grown pairs_same_looks; rm "$t"
