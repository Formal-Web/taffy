---- MODULE MC_FlexLines ----
EXTENDS FlexLines
VARIABLE in
S == {0, 2}
G == {0, 1}
SK == {"Definite", "MaxContent", "MinContent"}
SV == {2}
SP == {[kind |-> k, val |-> v] : k \in SK, v \in SV}
MX == {-1, 2}
MN == {-1, 2}
D == {TRUE, FALSE}
WF == {TRUE, FALSE}
Init == in \in Inputs
Next == UNCHANGED in
Invariant == in \in Inputs
====
