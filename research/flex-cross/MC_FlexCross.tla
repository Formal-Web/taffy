---- MODULE MC_FlexCross ----
EXTENDS FlexCross
VARIABLE in
S == {-99, 2}
MS == {0}
PB == {0}
MG == {0}
BM == {0, 1}
MT == {0}
BL == {FALSE, TRUE}
NC == {-99, 2}
NMIN == {-99, 0}
NMAX == {-99, 2}
PAD == {0, 1}
RW == {TRUE, FALSE}
Init == in \in Inputs
Next == UNCHANGED in
Invariant == in \in Inputs
====
