------------------------------ MODULE GridAlign ------------------------------
(* CSS Grid 1 §12.8 track alignment (https://www.w3.org/TR/css-grid-1/#algo-align)
   per-track offset distribution given the axis-level alignment scalars (start
   offset, first-track offset, spacing between non-first tracks). Mirrors
   align_tracks in src/compute/grid/alignment.rs after the scalar offsets have
   been computed once for the axis. *)
EXTENDS Integers, FiniteSets
CONSTANTS N, Bases, Starts, Firsts, Spacings
Items == 1..N
TrackType == {[b |-> b, active |-> a] : b \in Bases, a \in {TRUE, FALSE}}
Inputs ==
  {[tracks |-> t, start |-> s, first |-> f, spacing |-> g] :
    t \in [Items -> TrackType], s \in Starts, f \in Firsts, g \in Spacings}

RECURSIVE Walk(_, _, _, _, _, _, _)
Walk(tracks, first, spacing, i, total, seen, out) ==
  IF i > N THEN out
  ELSE LET active == tracks[i].active
           offset == IF active THEN (IF seen THEN spacing ELSE first) ELSE 0
       IN Walk(tracks, first, spacing, i + 1,
               total + offset + tracks[i].b,
               seen \/ active,
               [out EXCEPT ![i] = total + offset])

Reference(in) ==
  Walk(in.tracks, in.first, in.spacing, 1, in.start, FALSE, [i \in Items |-> -1])
=============================================================================
