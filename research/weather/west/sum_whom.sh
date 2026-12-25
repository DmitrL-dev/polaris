#!/bin/bash
# sum_whom.sh PAIRC WORDS: whom does she listen to? Only bodies of the contiguous states. Where they are she was never told.
# First in words, then by city: the share of weight given to bodies in the west in the five questions about twelve hours and more,
# against the share of such bodies among all.
t=$(mktemp); awk -F'\t' -v t="$t" 'function rad(x){return x*3.14159265/180} function far(a,b, d){d=sin(rad(la[a]))*sin(rad(la[b]))+cos(rad(la[a]))*cos(rad(la[b]))*cos(rad(lo[a]-lo[b])); return 6371*atan2(sqrt(1-d*d),d)}
function hears(c,q,b,k,w, d){if(!(b in in48)||b==c)return; d=far(c,b);W[q]+=w;K[q]+=w*d;if(lo[b]<lo[c])E[q]+=w;I[q,k]+=w;kinds[k]=1;if(q~/12|24/){cw[c]+=w;cd[c]+=w*d;if(lo[b]<lo[c])ce[c]+=w}}
NR==FNR{la[$2]=$3;lo[$2]=$4;if($3<50&&$3>24&&$4>-125)in48[$2]=1;next} FNR==1{next} $3!="all"||!($1 in in48){next}
{seen[$1]=1;w=$10<0?-$10:$10;if($4 in la)here[$4]=1;if($7 in la)here[$7]=1;hears($1,$2,$4,$5,w);hears($1,$2,$7,$8,w)}
END{print "series\tworld\tarm\ta\twest">t;for(a in seen){z0=0;e0=0;for(b in in48)if((b in here)&&b!=a){z++;z0++;d+=far(a,b);if(lo[b]<lo[a]){e++;e0++}}if(cw[a]>0){print "w\t"a"\tlistens\t0\t"ce[a]/cw[a]>t;print "w\t"a"\tthere_are\t0\t"e0/z0>t}}
printf "anybody at random: %.0f km away, %.0f%% to the west\n",d/z,100*e/z
for(q in W){printf "%-18s %5.0f km, %3.0f%% to the west; listens for",q,K[q]/W[q],100*E[q]/W[q];for(r=0;r<3;r++){b="";for(k in kinds)if(!((q,k) in used)&&I[q,k]>(b==""?0:I[q,b]))b=k;if(b!=""){used[q,b]=1;printf " %s %.0f%%",b,100*I[q,b]/W[q]}}print ""}}' "$(dirname "$0")/../data/stations.tsv" "$2"
"$1" "$t" 5 listens there_are; awk -F'\t' '{n[$3]++;s[$3]+=$5}END{for(k in n)if(k!="arm")printf "  %s %.3f, cities %d\n",k,s[k]/n[k],n[k]}' "$t"; rm "$t"
