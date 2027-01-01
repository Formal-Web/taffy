---- MODULE MC_GridStretch ----
EXTENDS GridStretch
VARIABLE in
B == {0, 2}
S == {1, 3}
M == {-1, 1, 3}
Init == in \in Inputs
Next == UNCHANGED in
Invariant == in \in Inputs
====
