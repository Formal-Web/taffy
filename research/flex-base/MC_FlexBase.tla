---- MODULE MC_FlexBase ----
EXTENDS FlexBase
VARIABLE in
B == {0, 2}
MS == {0, 3}
TMAX == {-1, 2}
PBS == {0, 1}
M == {0, 1}
Init == in \in Inputs
Next == UNCHANGED in
Invariant == in \in Inputs
====
