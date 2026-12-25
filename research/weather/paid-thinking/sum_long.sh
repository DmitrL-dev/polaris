#!/bin/bash
# sum_long.sh FILE: understanding by life, then paired differences with the unit being a line (Student, 95 %).
awk -F'\t' 'NR>1{k=$2 "\t" $3 "\t" $4;n[k]++;s[k]+=$6;l[k]+=$5;t[k]+=$7;p[$2]=1}END{for(q in p){print q;split("care whole",a," ");for(i=1;i<=2;i++){printf "  %-6s understood",a[i];for(g=0;g<4;g++)printf " %.3f",s[q "\t" a[i] "\t" g]/n[q "\t" a[i] "\t" g];printf "   lived";for(g=0;g<4;g++)printf " %.2f",l[q "\t" a[i] "\t" g]/n[q "\t" a[i] "\t" g];printf "   thoughts";for(g=0;g<4;g++)printf " %.0f",t[q "\t" a[i] "\t" g]/n[q "\t" a[i] "\t" g];print ""}}}' "$1"
awk -F'\t' 'NR>1{v[$2,$3,$4,$1]=$6;p[$2]=1;l[$1]=1}
function d(q,a,g,b,h,name,  x,m,s,z,e){m=s=z=0;for(x in l){e=v[q,a,g,x]-v[q,b,h,x];m++;s+=e;z+=e*e}s/=m;e=(m>60?1.99:2.01)*sqrt((z/m-s*s)*m/(m-1)/m);printf "  %-44s %+.3f [%+.3f; %+.3f] of %d\n",name,s,s-e,s+e,m}
END{for(q in p){print q;d(q,"care",3,"whole",3,"fourth life, with care - whole");d(q,"care",3,"care",1,"with care, fourth - second life");d(q,"whole",3,"whole",1,"whole, fourth - second life")}}' "$1"
