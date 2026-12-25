#!/bin/bash
# sum_calendar.sh FILE : understanding against the usual weather of the month and hour over the very same lives. Differences with Student's
# 95 % interval: over the twelve lineages of exam 9, over the 96 families of exam 10.
awk -F'\t' '$1=="paid"{q=int(4*log($4/3)/log(20));if(q>3)q=3;d[$2]+=$6-$7;m[$2]++;add("all lives",$6,$7);add($5==0?"first life, born empty":"children",$6,$7);add("price of a trial, quarter " q+1,$6,$7)}
function add(k,a,b){n[k]++;x[k]+=a;y[k]+=b}
END{print "exam 9, hers and the usual weather over the same lives:";split("all lives,first life, born empty,children",z,",");
printf "  %-34s %.3f %.3f\n","all lives",x["all lives"]/n["all lives"],y["all lives"]/n["all lives"];k="first life, born empty";printf "  %-34s %.3f %.3f\n",k,x[k]/n[k],y[k]/n[k];k="children";printf "  %-34s %.3f %.3f\n",k,x[k]/n[k],y[k]/n[k];
for(q=1;q<=4;q++){k="price of a trial, quarter " q;printf "  %-34s %.3f %.3f\n",k,x[k]/n[k],y[k]/n[k]}
for(l in d){e=d[l]/m[l];c++;s+=e;r+=e*e;up+=e>0}s/=c;h=2.201*sqrt((r/c-s*s)*c/(c-1)/c);printf "  hers - usual %+.4f [%+.4f; %+.4f] better in %d of %d lineages\n",s,s-h,s+h,up,c}' "$1"
awk -F'\t' '$1=="line"{p[$2]=1;k=$2 SUBSEP $5;n[k]++;x[k]+=$6;y[k]+=$7;e=$6-$7;s[k]+=e;r[k]+=e*e;up[k]+=e>0}
END{for(q in p){split(q,z,",");printf "exam 10, care with a memory of %d looks and the usual weather over the same lives:\n",z[3];for(g=0;g<4;g++){k=q SUBSEP g;m=s[k]/n[k];h=1.985*sqrt((r[k]/n[k]-m*m)*n[k]/(n[k]-1)/n[k]);printf "  life %d  %.3f %.3f  care - usual %+.3f [%+.3f; %+.3f] better in %d of %d families\n",g+1,x[k]/n[k],y[k]/n[k],m,m-h,m+h,up[k],n[k]}}}' "$1"
