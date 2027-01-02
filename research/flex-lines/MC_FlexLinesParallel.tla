---- MODULE MC_FlexLinesParallel ----
EXTENDS FlexLinesParallel
S == {0, 2}
G == {0}
SK == {"Definite"}
SV == {2}
SP == {[kind |-> k, val |-> v] : k \in SK, v \in SV}
MX == {-1}
MN == {-1}
D == {TRUE}
WF == {TRUE}
====
