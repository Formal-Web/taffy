---- MODULE MC_FlexLinesSequential ----
EXTENDS FlexLinesSequential
S == {0, 1, 2}
G == {0, 1}
SK == {"Definite", "MinContent"}
SV == {1, 2}
SP == {[kind |-> k, val |-> v] : k \in SK, v \in SV}
MX == {-1}
MN == {-1}
D == {TRUE, FALSE}
WF == {TRUE, FALSE}
====
