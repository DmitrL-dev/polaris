#!/bin/bash
# sum_rulers.sh PAIRS RULERS TABLES : what the usual weather of the month and hour scores alone, counted from every look of the past and from as
# few looks as the agent had; how far ahead of both the agent was in the first three exams; and tuned regression against the agent in the first.
# TABLES is the folder with our tables of the exams, the strict ones or the others.
P=$1; R=$2; T=$3; t=$(mktemp)
echo "the usual weather of the month and hour alone, counted from every look of the past, one in three hours:"
while IFS=/ read -r set which exams; do
  awk -F'\t' -v s="$set" -v w="$which" -v l="$exams" '$1==s&&$3==w{n++;t+=$5}END{printf "  %.3f in the %d cities of %s\n",t/n,n,l}' "$R"
done <<'LIST'
first/calendar/exams 1 and 2
home/calendar/exam 3
third/calendar/exams 4 to 7
fourth/calendar/exam 8
fifth/calendar/exams 9 and 10, scored as there
LIST
echo "counted from as few looks as the agent had:"
while IFS=/ read -r set which exams; do
  awk -F'\t' -v s="$set" -v w="$which" -v l="$exams" '$1==s&&$3==w{n++;t+=$5}END{printf "  %.3f with a look every %s\n",t/n,l}' "$R"
done <<'LIST'
first/calendar_4/12 hours, exam 1
first/calendar_16/two days, exams 1 and 2
home/calendar_16/two days, exam 3
home/calendar_48/six days, exam 3
third/calendar_4/12 hours, exam 4
third/calendar_16/two days, exam 4
fourth/calendar_2/six hours, exam 8
LIST
# against SET ALL FEW ARM ... : lines "city, arm, score" of the agent come from the pipe. The two calendars of the same cities join them.
against() {
  local set=$1 all=$2 few=$3 pairs=() arm; shift 3; for arm in "$@"; do pairs+=("$arm" from_all); [ "$few" = - ] || pairs+=("$arm" from_few); done
  awk -F'\t' -v OFS='\t' -v s="$set" -v a="$all" -v f="$few" 'BEGIN{print "series","world","arm","a","skill"}NR==FNR{print "w",$1,$2,0,$3;here[$1]=1;next}$1==s&&($3==a||$3==f)&&($2 in here){print "w",$2,($3==a?"from_all":"from_few"),0,$5}' - "$R" > "$t"
  awk -F'\t' 'NR>1{n[$3]++;s[$3]+=$5}END{for(k in n)printf "  %-8s %.3f in %d cities\n",k,s[k]/n[k],n[k]}' "$t" | sort; "$P" "$t" 5 "${pairs[@]}"; }
grown() { awk -F'\t' -v OFS='\t' 'NR>1&&$2!="a coin"{s[$1]+=$9/8}END{for(k in s)print k,"grown",s[k]}' "$T/first-exam/fixed/exam_$1.tsv"; }
echo "exam 1 against it, the reading repaired, a look every 12 hours, then every two days:"
grown a | against first calendar calendar_4 grown; grown b | against first calendar calendar_16 grown
echo "the same on the last question alone, warmer in 3 hours, a look every 12 hours:"
awk -F'\t' -v OFS='\t' '$2=="warmer in 3h"{print $1,"grown",$9}' "$T/first-exam/fixed/exam_a.tsv" | against first warmer warmer_4 grown
echo "exam 2 against it, the reading repaired:"
awk -F'\t' -v OFS='\t' 'NR>1&&$7==0&&$3!="jumbled"{print $2,$3,$5}' "$T/first-exam/fixed/places.tsv" | against first calendar calendar_16 apart mind placed
minds() { awk -F'\t' -v OFS='\t' 'NR>1&&$4==0&&$3~/^(apart|mind|home)$/{print $2,$3,$5}' "$T/home/homes_$1.tsv"; }
echo "exam 3 against it, a look every two days, then every six:"
minds a | against home calendar calendar_16 apart mind home; minds b | against home calendar calendar_48 apart mind home
echo "the newborn of exam 3, at birth and at the end of childhood:"
awk -F'\t' -v OFS='\t' 'NR>1&&$3=="heir"&&($4==0||$4==999){print $2,($4?"grown_up":"newborn"),$5}' "$T/home/newborn.tsv" | against home calendar - newborn grown_up
echo "regression on the signs and their pairs in the first exam with a look every two days, the reading repaired, all from one constant:"
(awk -F'\t' 'NR==1||$1=="first"&&$3!~/calendar|warmer/' "$R"; grown b | awk -F'\t' -v OFS='\t' '{print "first",$1,$2,0,$3}') > "$t"
awk -F'\t' 'NR>1{n[$3]++;s[$3]+=$5}END{for(k in n)printf "  %-9s %.3f\n",k,s[k]/n[k]}' "$t" | sort; "$P" "$t" 5 grown shrink_20 tuned grown; rm "$t"
